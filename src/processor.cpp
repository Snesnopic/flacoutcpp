#include "processor.hpp"
#include "optimizer.hpp"
#include "frame_writer.hpp"
#include "md5.hpp"
#include "FLAC/stream_decoder.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <vector>
#include <cstring>

namespace flacoutcpp {

// Per-worker decode range, for the parallel decode. These are thread_local
// rather than members because every worker shares one Processor as its libFLAC
// client_data, and the alternative -- a per-worker context struct -- would
// change all three callback signatures for one path's benefit.
static thread_local uint64_t t_range_lo = 0;
static thread_local uint64_t t_range_hi = UINT64_MAX;
/// End sample of the last frame this worker decoded, so its loop knows when it
/// has covered its range.
static thread_local uint64_t t_frame_end = 0;
/// Samples this worker wrote inside its range; a range with a hole decodes fewer.
static thread_local uint64_t t_written = 0;

// Frame-reuse bookkeeping under a *parallel* decode. Each worker records the
// frames it decodes with their byte ranges; the ranges are merged and sorted
// once every worker has joined. Ownership of a boundary frame is exactly one
// worker's: the seeking worker drops the frame the seek landed on (t_skip_rec)
// and the previous worker decodes one frame past its range to cover it, so the
// byte offsets chain unbroken across the join. The merge still dedups, as a
// guard rather than an expected case.
static thread_local std::vector<Processor::PendingFrameRec> t_frames;
/// Byte offset just past the previous frame this worker decoded; seeded from the
/// decoder's position right after the seek.
static thread_local uint64_t t_prev_end = 0;
/// Cleared per worker: a position query that fails once makes the whole map
/// unusable, and the merge must see that.
static thread_local bool t_pos_ok = true;
/// Set across a seek. FLAC__stream_decoder_seek_absolute delivers the frame it
/// lands on through the write callback *before* it returns, which is before
/// t_prev_end has been seeded -- so that one frame's byte_start is not knowable
/// here and the record must be dropped. The previous worker supplies it instead;
/// see the overlap in decode_parallel.
static thread_local bool t_skip_rec = false;

// ============================================================
// Constructor / destructor
// ============================================================

Processor::Processor(const std::string& in, const std::string& out,
                     ProcessorConfig config)
    : m_input(in), m_output(out), m_config(std::move(config)),
      m_messages(m_config.on_message) {}

Processor::~Processor() = default;

// ============================================================
// Raw metadata extraction
// Reads non-STREAMINFO metadata blocks verbatim from the FLAC
// container so we can splice them unchanged into the output.
// ============================================================

bool Processor::read_extra_metadata_blocks(
    std::vector<std::vector<uint8_t>>& out_blocks) const
{
    std::ifstream f(m_input, std::ios::binary);
    if (!f) return false;

    char magic[4];
    f.seekg((std::streamoff)m_flac_offset);
    f.read(magic, 4);
    if (f.gcount() < 4 || std::string(magic, 4) != "fLaC") return false;

    bool is_last = false;
    while (!is_last) {
        uint8_t hdr[4];
        f.read(reinterpret_cast<char*>(hdr), 4);
        // metadata ending before its last block is truncated: copying part of it would lose the rest
        if (f.gcount() < 4) return false;

        is_last      = (hdr[0] & 0x80u) != 0;
        uint8_t type = hdr[0] & 0x7Fu;
        uint32_t len = ((uint32_t)hdr[1] << 16)
                     | ((uint32_t)hdr[2] <<  8)
                     |  (uint32_t)hdr[3];

        std::vector<uint8_t> data(len);
        f.read(reinterpret_cast<char*>(data.data()), len);
        if (static_cast<uint32_t>(f.gcount()) < len) return false;

        if (type != 0) { // skip STREAMINFO (we re-generate it)
            // Store: 4-byte header (is_last cleared for now) + payload
            std::vector<uint8_t> block;
            block.reserve(4 + len);
            block.push_back(type & 0x7Fu); // is_last will be set by the caller
            block.push_back(hdr[1]);
            block.push_back(hdr[2]);
            block.push_back(hdr[3]);
            block.insert(block.end(), data.begin(), data.end());
            out_blocks.push_back(std::move(block));
        }
    }
    return true;
}

// Bytes of ID3v2 tags, and of the zero padding some taggers leave after them,
// in front of the "fLaC" marker; 0 when the file does not start that way.
static uint64_t id3v2_prefix_size(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    uint64_t end = 0;
    uint8_t h[10];
    while (f.seekg((std::streamoff)end) && f.read(reinterpret_cast<char*>(h), 10)) {
        if (std::memcmp(h, "ID3", 3) != 0 || h[3] < 2 || h[3] > 4 || h[4] == 0xFFu) break;
        uint64_t size = 0;
        bool syncsafe = true;
        for (int i = 6; i < 10; ++i) {
            syncsafe = syncsafe && (h[i] & 0x80u) == 0;
            size = (size << 7) | h[i];
        }
        if (!syncsafe) break;
        const bool footer = h[3] == 4 && (h[5] & 0x10u) != 0;
        end += 10 + size + (footer ? 10 : 0);
    }
    if (end == 0) return 0;
    f.clear();
    f.seekg((std::streamoff)end);
    for (int c = f.get(); c == 0; c = f.get()) ++end;
    // only a prefix the stream follows directly is one to skip
    char magic[4];
    f.clear();
    f.seekg((std::streamoff)end);
    return f.read(magic, 4) && std::memcmp(magic, "fLaC", 4) == 0 ? end : 0;
}

// libFLAC loses the stream behind more than one ID3v2 tag or behind padding
// after one, so a prefix is skipped here rather than left to the decoder.
// Positions stay absolute in the file either way.
bool Processor::init_decoder(FLAC__StreamDecoder* d,
                             FLAC__StreamDecoderMetadataCallback meta)
{
    if (m_flac_offset == 0)
        return FLAC__stream_decoder_init_file(d, m_input.c_str(), write_callback, meta,
                                              error_callback, this)
            == FLAC__STREAM_DECODER_INIT_STATUS_OK;
    if (m_flac_offset > (uint64_t)std::numeric_limits<long>::max()) return false;
    FILE* f = std::fopen(m_input.c_str(), "rb");
    if (!f) return false;
    if (std::fseek(f, (long)m_flac_offset, SEEK_SET) != 0) { std::fclose(f); return false; }
    // the decoder owns f from here and closes it
    return FLAC__stream_decoder_init_FILE(d, f, write_callback, meta, error_callback, this)
        == FLAC__STREAM_DECODER_INIT_STATUS_OK;
}

bool Processor::copy_trailing_data(std::ostream& out) const
{
    std::ifstream in(m_input, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const uint64_t size = (uint64_t)in.tellg();
    if (!m_frame_pos_ok || m_input_frames.empty()) {
        // without the frame map the audio's end is unknown: refuse rather than drop a trailing tag
        std::string end((size_t)std::min<uint64_t>(size, 160), '\0');
        in.seekg(-(std::streamoff)end.size(), std::ios::end);
        in.read(end.data(), (std::streamsize)end.size());
        const bool id3v1 = end.size() >= 128 && end.compare(end.size() - 128, 3, "TAG") == 0;
        return !id3v1 && end.find("APETAGEX") == std::string::npos;
    }
    const uint64_t audio_end = m_input_frames.back().byte_end;
    if (audio_end >= size) return true;
    in.seekg((std::streamoff)audio_end, std::ios::beg);
    std::vector<char> buf(1 << 16);
    while (in.read(buf.data(), (std::streamsize)buf.size()) || in.gcount() > 0)
        out.write(buf.data(), in.gcount());
    return !in.bad() && (bool)out;
}

// Vendor identity from a VORBIS_COMMENT block (type 4): the payload begins
// with a 32-bit little-endian length followed by the UTF-8 vendor string —
// which is where encoders identify themselves ("reference libFLAC x.y.z",
// "Lavf...", ...). Blocks are stored header+payload by
// read_extra_metadata_blocks, so the payload starts at offset 4.
static std::string vendor_from_blocks(
    const std::vector<std::vector<uint8_t>>& blocks)
{
    for (const auto& b : blocks) {
        if (b.size() < 8 || (b[0] & 0x7Fu) != 4u) continue;
        const uint32_t len = (uint32_t)b[4] | ((uint32_t)b[5] << 8)
                           | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
        if (8ull + len > b.size()) continue;
        std::string v(reinterpret_cast<const char*>(&b[8]), len);
        for (char& c : v)
            if ((unsigned char)c < 0x20) c = ' '; // keep the warning one-line
        return v;
    }
    return {};
}

// ------------------------------------------------------------
// SEEKTABLE (block type 3)
//
// The input's seek points describe the *input's* partition, and this encoder
// rewrites the stream with a different one -- so copying the block through
// verbatim ships offsets that point into the middle of our frames. libFLAC's
// own seek fails outright on such a file, and a player that trusts it lands in
// the wrong place. The block is therefore rebuilt from the frames actually
// emitted, in place: it keeps its size, so it can be patched after the audio
// is written the same way STREAMINFO is.
//
// A seek point is 18 bytes, all big-endian: target sample number (8), byte
// offset of that frame's header from the first frame header (8), and the
// frame's sample count (2). Sample number 0xFFFF'FFFF'FFFF'FFFF marks a
// placeholder point, which the format allows and requires to sort last.
// ------------------------------------------------------------
namespace {

// whether the FLAC stream at path decodes, without a decoder error, to samples whose MD5 is digest
bool decodes_to(const std::string& path, uint32_t channels, uint32_t bps, uint64_t samples,
                const std::array<uint8_t, 16>& digest, uint64_t trailing_bytes) {
    const uint64_t offset = id3v2_prefix_size(path);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const uint64_t fsize = (uint64_t)in.tellg();
    if (fsize < offset + trailing_bytes) return false;
    const uint64_t limit = fsize - offset - trailing_bytes;
    in.seekg((std::streamoff)offset, std::ios::beg);
    if (!in) return false;

    struct Check {
        std::ifstream& in;
        uint64_t remaining;
        uint32_t channels, bps;
        uint64_t decoded = 0;
        bool failed = false;
        detail::MD5 md5{};
        std::vector<uint8_t> buf{};
    } c{in, limit, channels, bps, 0, false, {}, {}};
    const auto read = [](const FLAC__StreamDecoder*, FLAC__byte buffer[], size_t* bytes,
                         void* data) -> FLAC__StreamDecoderReadStatus {
        auto& k = *static_cast<Check*>(data);
        if (k.remaining == 0) {
            *bytes = 0;
            return FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM;
        }
        const size_t want = (size_t)std::min<uint64_t>(*bytes, k.remaining);
        k.in.read(reinterpret_cast<char*>(buffer), (std::streamsize)want);
        *bytes = (size_t)k.in.gcount();
        k.remaining -= *bytes;
        return *bytes == 0 ? FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM
                           : FLAC__STREAM_DECODER_READ_STATUS_CONTINUE;
    };
    const auto write = [](const FLAC__StreamDecoder*, const FLAC__Frame* frame, const FLAC__int32* const buffer[],
                          void* data) -> FLAC__StreamDecoderWriteStatus {
        auto& k = *static_cast<Check*>(data);
        if (frame->header.channels != k.channels || frame->header.bits_per_sample != k.bps) {
            k.failed = true;
            return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
        }
        const uint32_t n = frame->header.blocksize;
        const int bytes = (int)(k.bps + 7) / 8;
        k.buf.resize((size_t)n * k.channels * (size_t)bytes);
        uint8_t* w = k.buf.data();
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t ch = 0; ch < k.channels; ++ch) {
                const uint32_t v = (uint32_t)buffer[ch][i];
                for (int b = 0; b < bytes; ++b)
                    *w++ = (uint8_t)(v >> (b * 8));
            }
        k.md5.update(k.buf.data(), k.buf.size());
        k.decoded += n;
        return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
    };
    const auto error = [](const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus, void* data) {
        static_cast<Check*>(data)->failed = true;
    };
    FLAC__StreamDecoder* d = FLAC__stream_decoder_new();
    if (!d) return false;
    if (FLAC__stream_decoder_init_stream(d, read, nullptr, nullptr, nullptr, nullptr,
                                         write, nullptr, error, &c)
        != FLAC__STREAM_DECODER_INIT_STATUS_OK) {
        FLAC__stream_decoder_delete(d);
        return false;
    }
    const bool ok = FLAC__stream_decoder_process_until_end_of_stream(d);
    FLAC__stream_decoder_finish(d);
    FLAC__stream_decoder_delete(d);
    return ok && !c.failed && c.decoded == samples && c.md5.digest() == digest;
}

constexpr size_t SEEKPOINT_BYTES = 18;
constexpr uint64_t SEEKPOINT_PLACEHOLDER = ~(uint64_t)0;

struct EmittedFrame {
    uint64_t first_sample;
    uint64_t offset;      // from the first byte of the first frame header
    uint32_t block_size;
};

uint64_t rd_be64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
    return v;
}
void wr_be(uint8_t* p, uint64_t v, int n) {
    for (int i = n - 1; i >= 0; --i) { p[i] = (uint8_t)(v & 0xFFu); v >>= 8; }
}
void wr_placeholder(uint8_t* p) {
    wr_be(p, SEEKPOINT_PLACEHOLDER, 8);
    wr_be(p + 8, 0, 8);
    wr_be(p + 16, 0, 2);
}

/// Rewrite `payload` (a SEEKTABLE block's payload, header excluded) so every
/// point names a frame in `frames`. Each surviving input target is snapped to
/// the frame containing it; targets that collapse onto the same frame merge,
/// since two points may not name one frame, and the freed slots become
/// placeholders. Point count -- and therefore block size -- never changes.
void rebuild_seektable(std::vector<uint8_t>& payload,
                       const std::vector<EmittedFrame>& frames)
{
    const size_t n = payload.size() / SEEKPOINT_BYTES;

    // Map each real input target onto the frame that contains it.
    std::vector<size_t> hits;
    hits.reserve(n);
    if (!frames.empty()) {
        for (size_t i = 0; i < n; ++i) {
            const uint64_t want = rd_be64(&payload[i * SEEKPOINT_BYTES]);
            if (want == SEEKPOINT_PLACEHOLDER) continue;
            const auto it = std::upper_bound(
                frames.begin(), frames.end(), want,
                [](uint64_t s, const EmittedFrame& f) { return s < f.first_sample; });
            if (it == frames.begin()) continue;             // before the stream
            const size_t k = (size_t)(it - frames.begin()) - 1;
            if (want >= frames[k].first_sample + frames[k].block_size) continue;  // past the end
            hits.push_back(k);
        }
        std::sort(hits.begin(), hits.end());
        hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
    }

    for (size_t i = 0; i < n; ++i) {
        uint8_t* p = &payload[i * SEEKPOINT_BYTES];
        if (i < hits.size()) {
            const EmittedFrame& f = frames[hits[i]];
            wr_be(p, f.first_sample, 8);
            wr_be(p + 8, f.offset, 8);
            wr_be(p + 16, f.block_size, 2);
        } else {
            wr_placeholder(p);
        }
    }
}

}  // namespace

// ============================================================
// Main pipeline
// ============================================================

bool Processor::process() {
    bool ok;
    try {
        ok = run();
    } catch (...) {
        m_messages.flush();
        throw;
    }
    m_messages.flush();
    return ok;
}

bool Processor::run() {
    // --- Step 1: collect raw extra metadata blocks ----
    m_flac_offset = id3v2_prefix_size(m_input);
    std::vector<std::vector<uint8_t>> extra_blocks;
    // ID3v2 tags in front of the stream go back in front of the output
    std::vector<char> id3v2_tags(m_config.copy_metadata ? (size_t)m_flac_offset : 0);
    // an output without the source's tags, pictures and other blocks would silently lose them
    if (m_config.copy_metadata) {
        std::ifstream f(m_input, std::ios::binary);
        if (!f.read(id3v2_tags.data(), (std::streamsize)id3v2_tags.size())
            || !read_extra_metadata_blocks(extra_blocks)) {
            m_messages.report(MessageLevel::error, "could not copy metadata from " + m_input);
            return false;
        }
    }

    // --- Step 2: decode PCM with libFLAC ----
    FLAC__StreamDecoder* decoder = FLAC__stream_decoder_new();
    if (!decoder) {
        m_messages.report(MessageLevel::error, "could not create a FLAC decoder for " + m_input);
        return false;
    }

    FLAC__stream_decoder_set_metadata_respond(decoder, FLAC__METADATA_TYPE_STREAMINFO);
    if (!init_decoder(decoder, metadata_callback)) {
        FLAC__stream_decoder_delete(decoder);
        m_messages.report(MessageLevel::error, "cannot open input file: " + m_input);
        return false;
    }
    // freed on every way out, a caller's parallel loop throwing to stop early included
    std::unique_ptr<FLAC__StreamDecoder, decltype(&FLAC__stream_decoder_delete)>
        decoder_owner(decoder, &FLAC__stream_decoder_delete);

    // For frame reuse we need each input frame's byte range. Decode metadata
    // first so the position query below lands on the first audio frame -- and,
    // for the parallel path, so STREAMINFO's sample count is known before the
    // buffers are sized.
    bool ok = FLAC__stream_decoder_process_until_end_of_metadata(decoder);
    if (ok && track_frames() &&
        !FLAC__stream_decoder_get_decode_position(decoder, &m_prev_frame_end))
        m_frame_pos_ok = false;
    // the buffers, the sample count check and the output header all come from STREAMINFO
    if (ok && (m_channels == 0 || m_total_samples == 0)) {
        m_messages.report(MessageLevel::error,
            m_channels == 0 ? "no STREAMINFO in " + m_input
                            : "the STREAMINFO of " + m_input + " gives no sample count");
        return false;
    }
    if (ok && (m_channels > 8 || m_bps < 4 || m_bps > 32)) {
        m_messages.report(MessageLevel::error, m_input + " has " + std::to_string(m_channels) + " channels of "
                          + std::to_string(m_bps) + " bits; flacoutcpp encodes 1-8 channels of 4-32 bits");
        return false;
    }

    // Parallel decode. libFLAC is single-threaded and its decode is a fixed cost
    // the search cannot hide: measured at 0.24 s of a 1.05 s run on a 4.7-minute
    // track at the leanest search settings, i.e. a quarter of the whole run.
    //
    // Frames are independent once you know where they start, and a seek is how a
    // worker finds out. Needs a sample count to size the buffers, so a STREAMINFO
    // without one keeps the serial path -- as do short files, where the seeks and
    // the extra decoder instances cost more than they save.
    const uint64_t align = (m_max_blocksize > 0) ? m_max_blocksize : 4096;
    unsigned nthr = ok ? decode_thread_count(m_total_samples, align) : 1;
    if (nthr > 1) {
        m_pcm_data.assign(m_channels, std::vector<int32_t>());
        for (auto& ch : m_pcm_data) ch.resize((size_t)m_total_samples);
        m_stream_mode = true;
        m_decode_failed.store(false, std::memory_order_relaxed);

        uint64_t rlen = (m_total_samples + nthr - 1) / nthr;
        rlen = ((rlen + align - 1) / align) * align;
        nthr = (unsigned)((m_total_samples + rlen - 1) / rlen);
        ok = decode_parallel(decoder, nthr, rlen);
        m_stream_mode = false;
    } else {
        ok = ok && FLAC__stream_decoder_process_until_end_of_stream(decoder);
        m_decoded_samples = m_pcm_data.empty() ? 0 : m_pcm_data[0].size();
    }
    // a failed parallel worker has reported its own cause
    const std::string stopped = ok || nthr > 1 ? std::string() :
        std::string(" (") + FLAC__StreamDecoderStateString[FLAC__stream_decoder_get_state(decoder)] + ")";
    decoder_owner.reset();

    if (!ok) {
        m_messages.report(MessageLevel::error, "could not decode " + m_input + stopped);
        return false;
    }
    // libFLAC recovers by dropping the frame or filling it with silence, which is
    // not the input's audio; flac itself stops here unless told -F
    if (m_decoder_error.load(std::memory_order_acquire)) {
        m_messages.report(MessageLevel::error, "could not decode " + m_input + " without errors");
        return false;
    }
    // a short stream would be written under a STREAMINFO that promises more
    if (m_decoded_samples != m_total_samples) {
        m_messages.report(MessageLevel::error,
            m_input + " decodes to " + std::to_string(m_decoded_samples)
            + " samples but its STREAMINFO declares " + std::to_string(m_total_samples));
        return false;
    }

    if (m_config.verbose)
        m_messages.report(MessageLevel::info,
            "Decoded " + std::to_string(m_total_samples) + " samples ("
            + std::to_string(m_channels) + " ch, " + std::to_string(m_bps) + " bps, "
            + std::to_string(m_sample_rate) + " Hz)");

    // --- Step 2b: MD5 over interleaved little-endian PCM, on its own thread ----
    //
    // The FLAC spec mandates MD5 over the raw audio (channel-interleaved,
    // little-endian, ceil(bps/8) bytes per sample). Nothing downstream needs the
    // digest until STREAMINFO is patched at the very end, and the hash depends
    // only on the decoded samples -- which the optimiser only reads. So it runs
    // beside the search instead of in front of it.
    //
    // Two changes, together worth ~1%:
    //
    //  - **Batched.** update() was being called once per *sample* with a 4-6 byte
    //    buffer, which is mostly call overhead; 4096 samples per call is not.
    //  - **Threaded.** MD5 is compute-bound at a few hundred MB/s and cannot be
    //    parallelised internally (it chains 64-byte blocks with no combine
    //    operator), so the only way to hide it is to overlap it with something
    //    else. Here that is the whole search.
    //
    // It costs one thread against the optimiser's pool for ~100 ms on a 5-minute
    // track, and buys all of it back on any configuration where the search is
    // shorter than the hash.
    const int bytes_per_sample = (m_bps + 7) / 8;
    detail::MD5 md5;
    // Joined by the guard below on *every* exit from here on. Without it an early
    // `return false` (a failed optimise, a failed open) would run ~std::thread on
    // a joinable thread, which is std::terminate rather than an error path.
    struct Joiner {
        std::thread& t;
        ~Joiner() { if (t.joinable()) t.join(); }
    };
    const auto hash = [this, bytes_per_sample, &md5]() {
        const uint32_t stride = m_channels * (uint32_t)bytes_per_sample;
        constexpr uint64_t BATCH = 4096;
        std::vector<uint8_t> buf((size_t)BATCH * stride);
        for (uint64_t at = 0; at < m_total_samples; ) {
            const uint64_t n = std::min<uint64_t>(BATCH, m_total_samples - at);
            uint8_t* w = buf.data();
            for (uint64_t i = 0; i < n; ++i)
                for (uint32_t c = 0; c < m_channels; ++c) {
                    const uint32_t v = (uint32_t)m_pcm_data[c][at + i];
                    for (int b = 0; b < bytes_per_sample; ++b)
                        *w++ = (uint8_t)(v >> (b * 8));
                }
            md5.update(buf.data(), (size_t)n * stride);
            at += n;
        }
    };
    // under the caller's parallel loop the hash waits to run beside the search instead
    std::thread md5_thread;
    if (!m_config.parallel_for) md5_thread = std::thread(hash);
    Joiner md5_joiner{md5_thread};

    // --- Step 2c: frame-reuse preparation ----
    // Validate that the recorded input frames tile the stream and load the
    // input bytes for payload splicing. Under exact-DP mode the grid-aligned
    // frames are also offered to the partitioning DP as exact-cost edges, so
    // the DP can mix the input's partition with its own.
    bool reuse = m_config.reuse_frames && m_frame_pos_ok && !m_input_frames.empty();
    if (const char* p = std::getenv("FLACOUT_DUMP_FRAMES")) {
        if (FILE* df = fopen(p, "w")) {
            for (const auto& x : m_input_frames)
                fprintf(df, "%llu %u %llu %llu\n", (unsigned long long)x.first_sample,
                        x.block_size, (unsigned long long)x.byte_start,
                        (unsigned long long)x.byte_end);
            fclose(df);
        }
    }
    std::vector<uint8_t> input_bytes;
    if (reuse) {
        uint64_t expect = 0;
        for (const auto& f : m_input_frames) {
            if (f.first_sample != expect || f.byte_end <= f.byte_start) { reuse = false; break; }
            expect += f.block_size;
        }
        if (expect != m_total_samples) reuse = false;
    }
    if (reuse) {
        std::ifstream inf(m_input, std::ios::binary);
        inf.seekg(0, std::ios::end);
        input_bytes.resize((size_t)inf.tellg());
        inf.seekg(0, std::ios::beg);
        inf.read(reinterpret_cast<char*>(input_bytes.data()),
                 (std::streamsize)input_bytes.size());
        if (!inf || input_bytes.size() < m_input_frames.back().byte_end)
            reuse = false;
    }

    std::vector<ReuseEdge> reuse_edges;
    if (reuse && m_config.exhaustive) {
        for (size_t i = 0; i < m_input_frames.size(); ++i) {
            const auto& f = m_input_frames[i];
            // Off-grid frames are usable too: the DP grows nodes at input
            // frame boundaries and bridges them to its grid.
            auto fb = FrameWriter::rewrite_frame(
                &input_bytes[f.byte_start], (size_t)(f.byte_end - f.byte_start),
                f.first_sample, f.block_size, m_sample_rate);
            if (fb.empty()) continue;
            reuse_edges.push_back(ReuseEdge{ f.first_sample, f.block_size,
                                             (uint32_t)fb.size(), (uint32_t)i });
        }
    }

    // --- Step 3: run optimiser ----
    // Resolve the patience default here rather than only in the CLI, so a
    // library caller that never touches Config::patience gets the same search
    // as `flacoutcpp` with no flags.
    const unsigned resolved_patience =
        m_config.patience < 0 ? m_config.max_candidates * 2
                              : (unsigned)m_config.patience;
    Optimizer opt(m_channels, m_bps, m_sample_rate, m_config.windows, m_config.max_threads,
                  m_config.exhaustive, m_config.verbose, m_config.max_candidates,
                  m_config.adaptive_windows, resolved_patience,
                  m_config.precision_rungs, m_config.dp_candidates,
                  m_config.lattice_sweeps);
    opt.set_messages(&m_messages);
    if (m_config.batch_pricer) opt.set_batch_pricer(m_config.batch_pricer);
    if (!reuse_edges.empty())
        opt.set_reuse_edges(std::move(reuse_edges));
    std::vector<BlockParams> blocks;
    if (m_config.parallel_for) {
        opt.set_parallel_for(m_config.parallel_for);
        m_config.parallel_for(2, [&](size_t i) {
            if (i == 0) blocks = opt.find_optimal_block_partitioning(m_pcm_data);
            else        hash();
        });
    } else {
        blocks = opt.find_optimal_block_partitioning(m_pcm_data);
    }

    // The search is done, so there is nothing left to overlap the hash with.
    // (Joiner would also join at scope exit, but the digest cannot be read before
    // the thread is done.)
    if (md5_thread.joinable()) md5_thread.join();
    const auto md5_digest = md5.digest();
    // frames that decode cleanly can still carry audio the input's signature disowns,
    // and a new signature would cover that up
    static constexpr uint8_t md5_unset[16] = {};
    if (std::memcmp(m_input_md5, md5_unset, 16) != 0
        && std::memcmp(m_input_md5, md5_digest.data(), 16) != 0) {
        m_messages.report(MessageLevel::error,
            "the audio of " + m_input + " does not match the MD5 in its STREAMINFO");
        return false;
    }

    if (blocks.empty()) {
        m_messages.report(MessageLevel::error, "optimizer produced no blocks for " + m_input);
        return false;
    }

    // Compute min/max block size (known before writing)
    uint32_t min_bs = std::numeric_limits<uint32_t>::max(), max_bs = 0;
    for (const auto& b : blocks) {
        min_bs = std::min(min_bs, b.block_size);
        max_bs = std::max(max_bs, b.block_size);
    }

    // --- Step 4: open a temporary output file and write header ----
    // Written to m_output + ".partial" and renamed into place only after a
    // fully successful write, so a failure or crash partway through never
    // leaves a corrupt/truncated file at m_output (nor clobbers a pre-existing
    // file there before we know we can replace it).
    // We need seekp() later to update STREAMINFO, so use fstream.
    const std::string tmp_output = m_output + ".partial";
    std::fstream out(tmp_output,
                     std::ios::binary | std::ios::out | std::ios::trunc);
    if (!out) {
        m_messages.report(MessageLevel::error, "cannot open output file: " + tmp_output);
        return false;
    }
    // a caller's parallel loop that throws to stop early must not leave it behind
    struct PartialGuard {
        const std::string& path;
        std::fstream&      out;
        bool               done = false;
        ~PartialGuard() {
            if (done) return;
            if (out.is_open()) out.close();
            std::remove(path.c_str());
        }
    } partial{tmp_output, out};

    out.write(id3v2_tags.data(), (std::streamsize)id3v2_tags.size());

    // 4-byte FLAC magic
    out.write("fLaC", 4);

    // STREAMINFO block (is_last = true only if there are no extra blocks)
    bool si_is_last = extra_blocks.empty();
    auto si_block = FrameWriter::make_streaminfo_block(
        si_is_last,
        min_bs, max_bs,
        0, 0,   // min/max framesize unknown at this point
        m_sample_rate, m_channels, m_bps, m_total_samples);
    out.write(reinterpret_cast<const char*>(si_block.data()),
              (std::streamsize)si_block.size());

    // Extra metadata blocks. A SEEKTABLE among them is written out as-is here
    // and patched once the frames it must describe exist; note where its
    // payload landed. Only the first is rebuilt — the format permits one.
    std::streamoff       seektable_at = -1;
    std::vector<uint8_t> seektable_pts;
    for (size_t i = 0; i < extra_blocks.size(); ++i) {
        bool is_last = (i == extra_blocks.size() - 1);
        auto& blk = extra_blocks[i];
        // Set/clear the is_last bit in the stored header byte
        if (is_last) blk[0] |= 0x80u;
        else         blk[0] &= 0x7Fu;
        if ((blk[0] & 0x7Fu) == 3u && blk.size() > 4 && seektable_at < 0) {
            seektable_at = (std::streamoff)out.tellp() + 4;   // skip the block header
            seektable_pts.assign(blk.begin() + 4, blk.end());
        }
        out.write(reinterpret_cast<const char*>(blk.data()),
                  (std::streamsize)blk.size());
    }
    const bool want_seektable = seektable_at >= 0
                             && seektable_pts.size() >= SEEKPOINT_BYTES;

    // --- Step 5: encode and write frames ----
    FrameWriter fw;
    uint32_t min_frm = std::numeric_limits<uint32_t>::max();
    uint32_t max_frm = 0;
    uint32_t emit_min_bs = std::numeric_limits<uint32_t>::max();
    uint32_t emit_max_bs = 0;
    size_t   total_written = 0;
    size_t   frames_reused = 0;
    size_t   frames_emitted = 0;

    // Only collected when a SEEKTABLE has to be rebuilt against it.
    std::vector<EmittedFrame> emitted;
    uint64_t emit_sample = 0;

    auto emit = [&](const std::vector<uint8_t>& fb, uint32_t bs) {
        ++frames_emitted;
        if (want_seektable)
            emitted.push_back(EmittedFrame{emit_sample, total_written, bs});
        emit_sample += bs;
        out.write(reinterpret_cast<const char*>(fb.data()),
                  (std::streamsize)fb.size());
        min_frm = std::min(min_frm, (uint32_t)fb.size());
        max_frm = std::max(max_frm, (uint32_t)fb.size());
        emit_min_bs = std::min(emit_min_bs, bs);
        emit_max_bs = std::max(emit_max_bs, bs);
        total_written += fb.size();
    };

    // Build one frame from a DP block: either a re-encode, or — when the DP
    // chose a reuse edge — the rewritten input frame it identified.
    auto build_frame = [&](const BlockParams& block,
                           uint64_t sample_number) -> std::vector<uint8_t> {
        if (block.reuse_index >= 0) {
            const auto& f = m_input_frames[(size_t)block.reuse_index];
            return FrameWriter::rewrite_frame(
                &input_bytes[f.byte_start], (size_t)(f.byte_end - f.byte_start),
                f.first_sample, f.block_size, m_sample_rate);
        }
        auto fb = fw.write_frame(block, m_pcm_data, sample_number,
                                 m_sample_rate, m_bps);
        // Debug builds: the optimizer's predicted frame size must equal what
        // the writer actually emitted, or the DP is optimizing a cost the
        // stream does not pay. (block.total_bits is exact here under -e;
        // heuristic blocks also come from compute_block.)
        assert(fb.size() * 8 ==
               FrameWriter::frame_bits(sample_number, block.block_size,
                                       m_sample_rate, block.total_bits));
        return fb;
    };

    // A frame depends on nothing but its block and its first sample, so frames
    // are built a batch at a time across the threads and handed out in order.
    std::vector<uint64_t> first_sample(blocks.size());
    uint64_t frame_start = 0;
    for (size_t k = 0; k < blocks.size(); ++k) {
        first_sample[k] = frame_start;
        frame_start += blocks[k].block_size;
    }
    unsigned build_threads = std::max(1u, std::thread::hardware_concurrency());
    if (m_config.max_threads > 0) build_threads = std::min(build_threads, m_config.max_threads);
    constexpr size_t BATCH_BYTES = size_t(32) << 20;
    std::vector<std::vector<uint8_t>> built;
    size_t built_from = 0;
    auto take_frame = [&](size_t k) -> std::vector<uint8_t> {
        if (k >= built_from + built.size()) {
            size_t end = k, bytes = 0;
            while (end < blocks.size() && (end == k || bytes < BATCH_BYTES))
                bytes += blocks[end++].total_bits / 8;
            built.assign(end - k, {});
            built_from = k;
            run_parallel(m_config.parallel_for, built.size(), build_threads, [&](size_t i) {
                built[i] = build_frame(blocks[k + i], first_sample[k + i]);
            });
        }
        return std::move(built[k - built_from]);
    };

    if (!reuse) {
        for (size_t k = 0; k < blocks.size(); ++k)
            emit(take_frame(k), blocks[k].block_size);
    } else {
        // Two-pointer walk over both partitions. A segment closes whenever
        // they hit a common sample boundary; whichever side spent fewer
        // bytes over the segment is emitted. Ties keep the re-encoded
        // frames, so a second pass over our own output is byte-stable.
        size_t bi = 0, ij = 0;
        uint64_t our_end = 0, in_end = 0;
        std::vector<std::pair<std::vector<uint8_t>, uint32_t>> ours, theirs;
        size_t our_sz = 0, in_sz = 0, our_reused = 0;
        bool   seg_ok = true; // false if any input frame failed to rewrite

        while (bi < blocks.size() || ij < m_input_frames.size()) {
            if (our_end <= in_end && bi < blocks.size()) {
                const size_t k = bi++;
                const auto& block = blocks[k];
                if (block.reuse_index >= 0) our_reused++;
                auto fb = take_frame(k);
                our_sz += fb.size();
                our_end += block.block_size;
                ours.emplace_back(std::move(fb), block.block_size);
            } else if (ij < m_input_frames.size()) {
                const auto& f = m_input_frames[ij++];
                auto fb = FrameWriter::rewrite_frame(
                    &input_bytes[f.byte_start],
                    (size_t)(f.byte_end - f.byte_start),
                    f.first_sample, f.block_size, m_sample_rate);
                if (fb.empty()) seg_ok = false;
                else in_sz += fb.size();
                in_end += f.block_size;
                theirs.emplace_back(std::move(fb), f.block_size);
            } else {
                break; // partitions disagree on total length; validated above
            }

            if (our_end == in_end && !ours.empty() && !theirs.empty()) {
                const bool take_input = seg_ok && in_sz < our_sz;
                auto& chosen = take_input ? theirs : ours;
                frames_reused += take_input ? theirs.size() : our_reused;
                for (auto& [fb, bs] : chosen) emit(fb, bs);
                ours.clear(); theirs.clear();
                our_sz = in_sz = 0; our_reused = 0;
                seg_ok = true;
            }
        }
    }

    // --- Step 5b: carry over what follows the input's audio (ID3v1, APEv2 tags) ----
    if (m_config.copy_metadata && !copy_trailing_data(out)) {
        m_messages.report(MessageLevel::error, "could not copy the data after the audio of " + m_input);
        out.close();
        std::remove(tmp_output.c_str());
        return false;
    }

    // --- Step 6: seek back and update STREAMINFO with frame sizes + MD5 ----
    // Block sizes come from the emitted frames — with reuse they can differ
    // from the DP's blocks.
    // Position: ID3v2 tags + fLaC(4) + STREAMINFO block header(4)
    out.seekp((std::streamoff)id3v2_tags.size() + 8, std::ios::beg);
    auto si_updated = FrameWriter::make_streaminfo_block(
        si_is_last, emit_min_bs, emit_max_bs,
        min_frm, max_frm,
        m_sample_rate, m_channels, m_bps, m_total_samples,
        md5_digest.data());
    // Write only the 34-byte payload (skip the 4-byte block header)
    out.write(reinterpret_cast<const char*>(si_updated.data() + 4), 34);

    // --- Step 6b: rebuild SEEKTABLE against the frames actually emitted ----
    if (want_seektable) {
        rebuild_seektable(seektable_pts, emitted);
        out.seekp(seektable_at, std::ios::beg);
        out.write(reinterpret_cast<const char*>(seektable_pts.data()),
                  (std::streamsize)seektable_pts.size());
    }

    out.flush();
    if (!out) {
        m_messages.report(MessageLevel::error, "write failed: " + tmp_output);
        out.close();
        std::remove(tmp_output.c_str());
        return false;
    }
    out.close();

    // Whole-file guarantee: if the finished file is still larger than what
    // shipping the input's own frames would cost, do that instead.
    //
    // Per-segment reuse alone does not get us here. It picks min(ours,
    // theirs), but "theirs" is the input's frames *rewritten* — and
    // rewrite_frame emits variable blocking strategy with a sample number
    // where libFLAC's fixed-blocksize output carried a frame number, which is
    // 1-2 UTF-8 bytes longer per frame. A segment can also fall back to our
    // side regardless of size if any input frame fails to rewrite. So reuse
    // bounds the output against what we could emit, not against the input,
    // and this fallback is what closes the gap.
    bool copied_through = false;
    if (m_config.reuse_frames) {
        std::ifstream a(tmp_output, std::ios::binary | std::ios::ate);
        const std::streamoff out_sz = a ? (std::streamoff)a.tellg() : -1;

        if (m_config.copy_metadata) {
            std::ifstream b(m_input, std::ios::binary | std::ios::ate);
            if (a && b && out_sz > (std::streamoff)b.tellg()) {
                b.seekg(0, std::ios::beg);
                std::ofstream repl(tmp_output, std::ios::binary | std::ios::trunc);
                repl << b.rdbuf();
                if (!repl) {
                    m_messages.report(MessageLevel::error, "copy-through write failed: " + tmp_output);
                    std::remove(tmp_output.c_str());
                    return false;
                }
                copied_through = true;
            }
        } else if (reuse && !m_input_frames.empty() && out_sz >= 0) {
            // -n asked for the metadata to be dropped, not for the guarantee
            // to be dropped with it. Ship the input's audio frames verbatim
            // under a fresh header carrying STREAMINFO alone: the input's own
            // STREAMINFO already describes exactly these frames (framing,
            // sample count, MD5), so it transfers unchanged apart from having
            // to become the last metadata block.
            constexpr uint64_t HDR = 4 + 4 + 34;  // "fLaC" + block header + payload
            const uint64_t audio_start = m_input_frames.front().byte_start;
            const uint64_t audio_end   = m_input_frames.back().byte_end;
            if (audio_end > audio_start && (uint64_t)out_sz > HDR + (audio_end - audio_start)) {
                std::ifstream b(m_input, std::ios::binary);
                std::vector<char> head(HDR);
                if (b && b.seekg((std::streamoff)m_flac_offset)
                      && b.read(head.data(), (std::streamsize)HDR)
                      && std::memcmp(head.data(), "fLaC", 4) == 0
                      && (head[4] & 0x7F) == 0                       // STREAMINFO
                      && ((uint8_t)head[5] << 16 | (uint8_t)head[6] << 8
                          | (uint8_t)head[7]) == 34) {
                    head[4] = (char)0x80;  // STREAMINFO, and now the last block
                    std::ofstream repl(tmp_output, std::ios::binary | std::ios::trunc);
                    repl.write(head.data(), (std::streamsize)HDR);
                    b.seekg((std::streamoff)audio_start, std::ios::beg);
                    std::vector<char> buf(1 << 16);
                    uint64_t left = audio_end - audio_start;
                    while (left > 0 && b && repl) {
                        const std::streamsize n =
                            (std::streamsize)std::min<uint64_t>(left, buf.size());
                        b.read(buf.data(), n);
                        repl.write(buf.data(), b.gcount());
                        left -= (uint64_t)b.gcount();
                        if (b.gcount() == 0) break;
                    }
                    if (!repl || left != 0) {
                        m_messages.report(MessageLevel::error, "copy-through write failed: " + tmp_output);
                        std::remove(tmp_output.c_str());
                        return false;
                    }
                    copied_through = true;
                }
            }
        }
    }

    // -W: the reuse comparison doubles as a detector for "the input encoder
    // beat this search somewhere" — surface that, with the culprit's vendor
    // identity when its metadata carries one.
    if (m_config.warn_superior && (frames_reused > 0 || copied_through)) {
        std::vector<std::vector<uint8_t>> fresh;
        const auto* blocks_src = &extra_blocks;
        if (!m_config.copy_metadata) {  // -n skipped the metadata read; do it now
            read_extra_metadata_blocks(fresh);
            blocks_src = &fresh;
        }
        const std::string vendor = vendor_from_blocks(*blocks_src);
        std::string w = copied_through
            ? std::string("the entire input was copied through — "
                          "the re-encode would have been larger")
            : "input frames beat the re-encode for " + std::to_string(frames_reused)
              + " of " + std::to_string(frames_emitted) + " frames";
        w += " (input encoder: "
             + (vendor.empty() ? std::string("unknown") : "\"" + vendor + "\"")
             + ").";
        m_messages.report(MessageLevel::warning, std::move(w));
    }

    // the output replaces the input only if it decodes to the input's audio
    uint64_t trailing_bytes = 0;
    if (m_config.copy_metadata && m_frame_pos_ok && !m_input_frames.empty()) {
        std::ifstream inf_sz(m_input, std::ios::binary | std::ios::ate);
        if (inf_sz) {
            const uint64_t in_sz = (uint64_t)inf_sz.tellg();
            if (in_sz > m_input_frames.back().byte_end)
                trailing_bytes = in_sz - m_input_frames.back().byte_end;
        }
    }
    if (!decodes_to(tmp_output, m_channels, m_bps, m_total_samples, md5_digest, trailing_bytes)) {
        m_messages.report(MessageLevel::error, "the encoded output of " + m_input
                          + " does not decode to its audio");
        std::remove(tmp_output.c_str());
        return false;
    }

    // std::rename doesn't replace an existing file on Windows
    std::error_code ec;
    std::filesystem::rename(tmp_output, m_output, ec);
    if (ec) {
        m_messages.report(MessageLevel::error, "could not finalize output file: " + m_output
                          + " (renaming " + tmp_output + ": " + ec.message() + ")");
        std::remove(tmp_output.c_str());
        return false;
    }
    partial.done = true;

    if (m_config.verbose) {
        if (copied_through)
            m_messages.report(MessageLevel::info,
                "Output would exceed the input; copied the input through unchanged.");
        else
            m_messages.report(MessageLevel::info,
                "Wrote " + std::to_string(total_written) + " bytes of audio data ("
                + std::to_string(blocks.size()) + " frames, min=" + std::to_string(emit_min_bs)
                + " max=" + std::to_string(emit_max_bs) + " samples/frame"
                + (frames_reused
                   ? ", " + std::to_string(frames_reused) + " input frames reused"
                   : std::string())
                + ").");
    }
    return true;
}

// ============================================================
// libFLAC decoder callbacks
// ============================================================

unsigned Processor::decode_thread_count(uint64_t total_samples, uint64_t align) const
{
    unsigned n = m_config.max_threads ? m_config.max_threads : std::thread::hardware_concurrency();
    n = std::max(1u, std::min(n ? n / 2 : 1u, 8u));
    if (const char* e = std::getenv("FLACOUT_DECODE_THREADS"))
        n = (unsigned)std::max(1, std::min(32, atoi(e)));
    // Below a few ranges the seeks and extra decoder instances cost more than
    // they save, and a range shorter than one frame cannot be split at all.
    if (align == 0 || total_samples < 4 * align) n = 1;
    return n;
}

void Processor::merge_input_frames(std::vector<std::vector<PendingFrameRec>>& per_worker)
{
    m_input_frames.clear();
    std::vector<PendingFrameRec> all;
    for (auto& v : per_worker) {
        if (v.empty() && !m_frame_pos_ok) return;
        all.insert(all.end(), v.begin(), v.end());
    }
    std::sort(all.begin(), all.end(),
              [](const PendingFrameRec& a, const PendingFrameRec& b) {
                  return a.first_sample < b.first_sample;
              });
    // Guard: workers are supposed to own boundary frames exclusively, but a
    // duplicate is harmless as long as only one copy is kept.
    uint64_t expect = 0;
    for (const auto& f : all) {
        if (!m_input_frames.empty() &&
            f.first_sample == m_input_frames.back().first_sample) continue;
        if (f.first_sample != expect || f.byte_end <= f.byte_start) {
            m_frame_pos_ok = false;
            m_input_frames.clear();
            return;
        }
        m_input_frames.push_back(InputFrame{f.first_sample, f.block_size,
                                            f.byte_start, f.byte_end});
        expect += f.block_size;
    }
    if (expect != m_total_samples) { m_frame_pos_ok = false; m_input_frames.clear(); }
}

bool Processor::decode_parallel(FLAC__StreamDecoder* first, unsigned nthr,
                               uint64_t range_len)
{
    std::vector<std::vector<PendingFrameRec>> per_worker(nthr);
    std::vector<uint8_t> pos_ok(nthr, 1);
    std::vector<uint64_t> written(nthr, 0);

    const auto worker = [this, range_len, first, &per_worker, &pos_ok, &written](size_t i) {
        const uint64_t lo = (uint64_t)i * range_len;
        const uint64_t hi = std::min(lo + range_len, m_total_samples);
        // a pooled thread may have run another range before this one
        t_range_lo = lo;
        t_range_hi = hi;
        t_frame_end = 0;
        t_written = 0;
        t_frames.clear();
        t_pos_ok = track_frames();
        t_prev_end = 0;
        t_skip_rec = false;

        FLAC__StreamDecoder* d = first;
        bool own = false;
        if (i != 0) {
            d = FLAC__stream_decoder_new();
            if (!d || !init_decoder(d, nullptr)) {
                if (d) FLAC__stream_decoder_delete(d);
                m_messages.report(MessageLevel::error, "could not open a second decoder on " + m_input);
                m_decode_failed.store(true, std::memory_order_release);
                return;
            }
            own = true;
            // The seek hands the landing frame to the write callback before
            // it returns; that record is the previous worker's to make.
            t_skip_rec = true;
            const bool seek_ok = FLAC__stream_decoder_seek_absolute(d, lo);
            t_skip_rec = false;
            if (!seek_ok) {
                FLAC__stream_decoder_delete(d);
                m_messages.report(MessageLevel::error,
                    "could not seek to sample " + std::to_string(lo) + " of " + m_input);
                m_decode_failed.store(true, std::memory_order_release);
                return;
            }
        }
        // The byte offset the first frame starts at: after the seek for a
        // worker that seeked, after the metadata for worker 0 (which the
        // caller has already positioned).
        if (t_pos_ok && !FLAC__stream_decoder_get_decode_position(d, &t_prev_end))
            t_pos_ok = false;

        // Reuse needs one frame of overlap past the range end. The next
        // worker seeks to `hi` and cannot record the frame it lands on, so
        // this worker decodes it: `hi + 1` keeps going through a frame that
        // ends exactly at the boundary and stops on one that crosses it
        // (already the next worker's landing frame, hence already covered).
        // The extra samples are clipped away by range, so only the byte map
        // grows. Without a frame map to record there is no overlap.
        const uint64_t cover = (track_frames() && hi < m_total_samples)
                             ? hi + 1 : hi;

        bool ok = true;
        for (;;) {
            const FLAC__StreamDecoderState st = FLAC__stream_decoder_get_state(d);
            if (st == FLAC__STREAM_DECODER_END_OF_STREAM) break;
            if (st == FLAC__STREAM_DECODER_ABORTED ||
                st == FLAC__STREAM_DECODER_OGG_ERROR ||
                st == FLAC__STREAM_DECODER_SEEK_ERROR ||
                st == FLAC__STREAM_DECODER_MEMORY_ALLOCATION_ERROR) { ok = false; break; }
            if (!FLAC__stream_decoder_process_single(d)) { ok = false; break; }
            if (t_frame_end >= cover) break;
        }
        if (!ok) {
            m_messages.report(MessageLevel::error,
                "decoding " + m_input + " from sample " + std::to_string(lo) + " stopped ("
                + FLAC__StreamDecoderStateString[FLAC__stream_decoder_get_state(d)] + ")");
            m_decode_failed.store(true, std::memory_order_release);
        }
        if (own) FLAC__stream_decoder_delete(d);

        per_worker[i] = std::move(t_frames);
        pos_ok[i] = t_pos_ok ? 1 : 0;
        written[i] = t_written;
    };
    if (m_config.parallel_for) {
        m_config.parallel_for(nthr, worker);
    } else {
        std::vector<std::thread> workers;
        for (unsigned i = 0; i < nthr; ++i) workers.emplace_back(worker, i);
        for (auto& t : workers) if (t.joinable()) t.join();
    }

    if (track_frames()) {
        for (unsigned i = 0; i < nthr; ++i)
            if (!pos_ok[i]) { m_frame_pos_ok = false; break; }
        if (m_frame_pos_ok) merge_input_frames(per_worker);
        else                m_input_frames.clear();
    }
    m_decoded_samples = 0;
    for (uint64_t n : written) m_decoded_samples += n;
    return !m_decode_failed.load(std::memory_order_acquire);
}

FLAC__StreamDecoderWriteStatus Processor::write_callback(
    const FLAC__StreamDecoder* decoder, const FLAC__Frame* frame,
    const FLAC__int32* const buffer[], void* client_data)
{
    auto* self = static_cast<Processor*>(client_data);
    uint32_t nch   = frame->header.channels;
    uint32_t bsize = frame->header.blocksize;

    // libFLAC does not hold a frame to STREAMINFO's shape, and every buffer from here on is sized by it
    if (nch != self->m_channels) {
        self->m_messages.report(MessageLevel::error,
            "the STREAMINFO of " + self->m_input + " declares " + std::to_string(self->m_channels)
            + " channels, one of its frames has " + std::to_string(nch));
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    if (frame->header.bits_per_sample != self->m_bps) {
        self->m_messages.report(MessageLevel::error,
            "the STREAMINFO of " + self->m_input + " declares " + std::to_string(self->m_bps)
            + " bits per sample, one of its frames has " + std::to_string(frame->header.bits_per_sample));
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    if (self->m_max_blocksize > 0 && bsize > self->m_max_blocksize) {
        self->m_messages.report(MessageLevel::error,
            "the STREAMINFO of " + self->m_input + " declares max blocksize "
            + std::to_string(self->m_max_blocksize) + ", one of its frames has " + std::to_string(bsize));
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }

    if (self->m_stream_mode) {
        // The frame carries its own position, so a thread that seeked into the
        // middle of the stream writes to the right place and ranges may complete
        // in any order.
        uint64_t at;
        if (frame->header.number_type == FLAC__FRAME_NUMBER_TYPE_SAMPLE_NUMBER)
            at = frame->header.number.sample_number;
        else
            at = (uint64_t)frame->header.number.frame_number * bsize;

        // Clip to this worker's range. A seek lands on the frame *containing* the
        // target sample, so the first frame usually starts before it -- those
        // samples belong to the previous range and are written by its owner.
        // Clipping keeps exactly one writer per sample rather than relying on two
        // writers agreeing.
        const uint64_t lo = std::max(at, t_range_lo);
        const uint64_t hi = std::min(at + bsize,
                                     std::min(t_range_hi, self->m_total_samples));
        t_frame_end = at + bsize;
        if (hi > lo) {
            for (uint32_t c = 0; c < nch; ++c)
                std::memcpy(self->m_pcm_data[c].data() + lo,
                            buffer[c] + (lo - at),
                            (size_t)(hi - lo) * sizeof(int32_t));
            t_written += hi - lo;
        }

        // Reuse needs every input frame's byte range. Recorded per worker and
        // merged after the join -- unlike the sample data, this cannot be placed
        // by position, because the byte offsets only chain within one decoder.
        if (t_skip_rec) {
            // Delivered by the seek, not by this worker's decode loop. Its
            // byte_start would be a stale t_prev_end, and at a mid-frame landing
            // its header is a synthetic partial (libFLAC shifts off the samples
            // before the target and shortens blocksize to match), which is not a
            // frame that exists in the file at all. Either way the previous
            // worker records this frame properly.
            t_skip_rec = false;
        } else if (self->track_frames() && t_pos_ok) {
            uint64_t end = 0;
            if (FLAC__stream_decoder_get_decode_position(decoder, &end)) {
                t_frames.push_back(Processor::PendingFrameRec{at, bsize, t_prev_end, end});
                t_prev_end = end;
            } else {
                t_pos_ok = false;
                t_frames.clear();
            }
        }

        return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
    }

    if (self->m_pcm_data.empty())
        self->m_pcm_data.resize(nch);

    // Frame-reuse bookkeeping: the decode position after a frame is that
    // frame's end; its start is the previous frame's end. Sample position
    // comes from the running decode count, so it is right for both fixed-
    // and variable-blocksize inputs.
    if (self->track_frames() && self->m_frame_pos_ok) {
        uint64_t end = 0;
        if (FLAC__stream_decoder_get_decode_position(decoder, &end)) {
            self->m_input_frames.push_back(InputFrame{
                (uint64_t)self->m_pcm_data[0].size(), bsize,
                self->m_prev_frame_end, end });
            self->m_prev_frame_end = end;
        } else {
            self->m_frame_pos_ok = false;
            self->m_input_frames.clear();
        }
    }

    for (uint32_t c = 0; c < nch; ++c)
        self->m_pcm_data[c].insert(
            self->m_pcm_data[c].end(), buffer[c], buffer[c] + bsize);

    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

void Processor::error_callback(
    const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus status, void* client_data)
{
    auto* self = static_cast<Processor*>(client_data);
    self->m_decoder_error.store(true, std::memory_order_release);
    self->m_messages.report(MessageLevel::error, "decoder error in " + self->m_input + ": "
                            + FLAC__StreamDecoderErrorStatusString[status]);
}

void Processor::metadata_callback(
    const FLAC__StreamDecoder*, const FLAC__StreamMetadata* metadata, void* client_data)
{
    auto* self = static_cast<Processor*>(client_data);
    if (metadata->type == FLAC__METADATA_TYPE_STREAMINFO) {
        self->m_sample_rate   = metadata->data.stream_info.sample_rate;
        self->m_channels      = metadata->data.stream_info.channels;
        self->m_bps           = metadata->data.stream_info.bits_per_sample;
        self->m_total_samples = metadata->data.stream_info.total_samples;
        std::memcpy(self->m_input_md5, metadata->data.stream_info.md5sum, 16);
        // Only used to align the parallel decode's ranges onto frame boundaries.
        self->m_max_blocksize = metadata->data.stream_info.max_blocksize;
    }
}

} // namespace flacoutcpp
