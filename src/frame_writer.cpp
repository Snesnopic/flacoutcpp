#include "frame_writer.hpp"
#include <array>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace flacoutcpp {

// ============================================================
// Helpers: encode frame-header variable-length fields
// ============================================================

// FLAC block-size codes (4 bits in frame header).
// Returns the 4-bit code; also writes the optional trailing byte(s) into bw_extra.
static uint8_t blocksize_code(uint32_t bs, uint32_t& extra_val, int& extra_bits) {
    extra_bits = 0;
    switch (bs) {
        case 192:   return 0x1;
        case 576:   return 0x2;
        case 1152:  return 0x3;
        case 2304:  return 0x4;
        case 4608:  return 0x5;
        case 256:   return 0x8;
        case 512:   return 0x9;
        case 1024:  return 0xA;
        case 2048:  return 0xB;
        case 4096:  return 0xC;
        case 8192:  return 0xD;
        case 16384: return 0xE;
        case 32768: return 0xF;
        default:
            if (bs <= 256) {
                extra_val  = bs - 1;   // 8-bit
                extra_bits = 8;
                return 0x6;
            } else {
                extra_val  = bs - 1;   // 16-bit
                extra_bits = 16;
                return 0x7;
            }
    }
}

static uint8_t samplerate_code(uint32_t sr, uint32_t& extra_val, int& extra_bits) {
    extra_bits = 0;
    switch (sr) {
        case 88200:  return 0x1;
        case 176400: return 0x2;
        case 192000: return 0x3;
        case 8000:   return 0x4;
        case 16000:  return 0x5;
        case 22050:  return 0x6;
        case 24000:  return 0x7;
        case 32000:  return 0x8;
        case 44100:  return 0x9;
        case 48000:  return 0xA;
        case 96000:  return 0xB;
        default:
            if (sr % 1000 == 0 && sr / 1000 <= 255) {
                extra_val = sr / 1000; extra_bits = 8; return 0xC;
            } else if (sr <= 65535) {
                extra_val = sr; extra_bits = 16; return 0xD;
            } else if (sr % 10 == 0 && sr / 10 <= 65535) {
                extra_val = sr / 10; extra_bits = 16; return 0xE;
            }
            return 0x0; // get from STREAMINFO (shouldn't happen)
    }
}

// Byte length of FLAC's extended UTF-8 coding for sample numbers (up to 36
// bits, 7-byte form). Must match BitWriter::write_utf8.
static uint32_t utf8_len(uint64_t v) {
    if (v < 0x80ULL)        return 1;
    if (v < 0x800ULL)       return 2;
    if (v < 0x10000ULL)     return 3;
    if (v < 0x200000ULL)    return 4;
    if (v < 0x4000000ULL)   return 5;
    if (v < 0x80000000ULL)  return 6;
    return 7;
}

uint32_t FrameWriter::frame_bits(uint64_t start_sample, uint32_t block_size,
                                 uint32_t sample_rate, uint32_t payload_bits)
{
    uint32_t extra_val; int bs_extra_bits, sr_extra_bits;
    (void)blocksize_code(block_size, extra_val, bs_extra_bits);
    (void)samplerate_code(sample_rate, extra_val, sr_extra_bits);

    // sync+reserved+blocking(16) + bs code(4) + sr code(4)
    // + channel assignment(4) + bps(3) + reserved(1) = 32
    uint32_t bits = 32u
                  + 8u * utf8_len(start_sample)
                  + (uint32_t)bs_extra_bits
                  + (uint32_t)sr_extra_bits
                  + 8u;                              // CRC-8
    // The header is a whole number of bytes by construction, so the footer's
    // pad to a byte boundary depends only on the payload.
    bits += payload_bits + (8u - payload_bits % 8u) % 8u;
    bits += 16u;                                     // CRC-16
    return bits;
}

uint8_t FrameWriter::encode_bps(uint32_t bps) {
    switch (bps) {
        case 8:  return 0x1;
        case 12: return 0x2;
        case 16: return 0x4;
        case 20: return 0x5;
        case 24: return 0x6;
        case 32: return 0x7;
        default: return 0x0; // get from STREAMINFO
    }
}

std::vector<uint8_t> FrameWriter::rewrite_frame(
    const uint8_t* in, size_t len,
    uint64_t sample_number, uint32_t block_size, uint32_t sample_rate)
{
    // Parse just enough of the input header to find the payload. Layout:
    // sync(14) res(1) blocking(1) | bs code(4) sr code(4) | ch(4) bps(3)
    // res(1) | UTF-8 number (1-7 B) | bs extra (0-2 B) | sr extra (0-2 B) |
    // CRC-8. Subframes follow byte-aligned; the last 2 bytes are CRC-16.
    // The sync code is 14 bits (0b11111111111110), so in[1]'s top *six* bits
    // are part of it — mask 0xFC, not 0xF8, which would leave the sync's last
    // bit unchecked and accept 0b111111xx. Unreachable today (callers pass
    // ranges libFLAC's own decode-position tracking identified as frames), but
    // this is the guard that decides whether the fallback-to-{} path fires.
    if (len < 8 || in[0] != 0xFF || (in[1] & 0xFCu) != 0xF8u)
        return {};
    const uint8_t bs_code_in = (uint8_t)(in[2] >> 4);
    const uint8_t sr_code_in = (uint8_t)(in[2] & 0x0F);

    size_t utf8_bytes = 0;
    const uint8_t lead = in[4];
    if      ((lead & 0x80u) == 0x00u) utf8_bytes = 1;
    else if ((lead & 0xE0u) == 0xC0u) utf8_bytes = 2;
    else if ((lead & 0xF0u) == 0xE0u) utf8_bytes = 3;
    else if ((lead & 0xF8u) == 0xF0u) utf8_bytes = 4;
    else if ((lead & 0xFCu) == 0xF8u) utf8_bytes = 5;
    else if ((lead & 0xFEu) == 0xFCu) utf8_bytes = 6;
    else if (lead == 0xFEu)           utf8_bytes = 7;
    else return {};

    size_t bs_extra_in = (bs_code_in == 0x6) ? 1 : (bs_code_in == 0x7) ? 2 : 0;
    size_t sr_extra_in = (sr_code_in == 0xC) ? 1
                       : (sr_code_in == 0xD || sr_code_in == 0xE) ? 2 : 0;
    const size_t hdr_len = 4 + utf8_bytes + bs_extra_in + sr_extra_in + 1;
    if (len < hdr_len + 2) return {};
    const uint8_t* payload     = in + hdr_len;
    const size_t   payload_len = len - hdr_len - 2; // strip input CRC-16

    BitWriter bw;
    bw.write_bits(0x3FFE, 14);
    bw.write_bits(0, 1);
    bw.write_bits(1, 1);  // variable blocking strategy, like write_frame

    uint32_t bs_extra_val = 0; int bs_extra_bits = 0;
    bw.write_bits(blocksize_code(block_size, bs_extra_val, bs_extra_bits), 4);
    uint32_t sr_extra_val = 0; int sr_extra_bits = 0;
    bw.write_bits(samplerate_code(sample_rate, sr_extra_val, sr_extra_bits), 4);

    bw.write_bits(in[3], 8);  // channel assignment + bps + reserved, verbatim

    bw.write_utf8(sample_number);
    if (bs_extra_bits > 0) bw.write_bits(bs_extra_val, bs_extra_bits);
    if (sr_extra_bits > 0) bw.write_bits(sr_extra_val, sr_extra_bits);
    bw.write_bits(bw.crc8(0, bw.byte_size()), 8);

    for (size_t i = 0; i < payload_len; ++i)
        bw.write_bits(payload[i], 8);

    uint16_t crc16 = bw.crc16(0, bw.byte_size());
    bw.write_bits(crc16 >> 8,   8);
    bw.write_bits(crc16 & 0xFF, 8);
    return bw.buffer();
}

// ============================================================
// Main frame serialization
// ============================================================

std::vector<uint8_t> FrameWriter::write_frame(
    const BlockParams&                        params,
    const std::vector<std::vector<int32_t>>& pcm_data,
    uint64_t                                  sample_number,
    uint32_t                                  sample_rate,
    uint32_t                                  bps)
{
    const uint32_t nch      = (uint32_t)pcm_data.size();
    const uint32_t bsize    = params.block_size;
    const int      sm       = params.stereo_mode;

    // --- Build transformed channel buffers ---------------------------------
    // for joint-stereo modes we encode the decorrelated signal, while pcm_data is always L/R
    assert(nch >= 1 && nch <= 8);
    assert(params.subframes.size() >= nch);
    std::array<uint32_t, 8> bps_ch;
    bps_ch.fill(bps);   // effective bps per channel

    std::vector<int32_t> mid;
    std::vector<int32_t> side32;
    std::vector<int64_t> side64;
    int side_ch = -1;
    int mid_ch  = -1;

    if (nch == 2 && sm != 0) {
        const auto& L = pcm_data[0];
        const auto& R = pcm_data[1];
        side_ch = (sm == 9) ? 0 : 1;
        bps_ch[(size_t)side_ch] = bps + 1;
        if (sm == 10) {
            mid_ch = 0;
            mid.resize(bsize);
            for (uint32_t i = 0; i < bsize; ++i)
                mid[i] = (int32_t)(((int64_t)L[sample_number + i] + (int64_t)R[sample_number + i]) >> 1);
        }
        if (bps == 32) {
            side64.resize(bsize);
            for (uint32_t i = 0; i < bsize; ++i)
                side64[i] = (int64_t)L[sample_number + i] - (int64_t)R[sample_number + i];
        } else {
            side32.resize(bsize);
            for (uint32_t i = 0; i < bsize; ++i)
                side32[i] = (int32_t)((int64_t)L[sample_number + i] - (int64_t)R[sample_number + i]);
        }
    }

    // --- Build frame -------------------------------------------------------
    BitWriter bw;
    const size_t frame_start = 0;

    // Sync + reserved(0) + blocking_strategy(1=variable)
    bw.write_bits(0x3FFE, 14);
    bw.write_bits(0, 1);
    bw.write_bits(1, 1);  // variable blocking strategy → sample-number addressing

    // Block size (4 bits header code + optional trailing bytes)
    uint32_t bs_extra_val = 0; int bs_extra_bits = 0;
    uint8_t  bs_code = blocksize_code(bsize, bs_extra_val, bs_extra_bits);
    bw.write_bits(bs_code, 4);

    // Sample rate (4 bits + optional trailing bytes)
    uint32_t sr_extra_val = 0; int sr_extra_bits = 0;
    uint8_t  sr_code = samplerate_code(sample_rate, sr_extra_val, sr_extra_bits);
    bw.write_bits(sr_code, 4);

    // Channel assignment (4 bits)
    uint8_t ch_assign;
    if (nch == 2 && sm != 0) {
        ch_assign = (uint8_t)sm;        // 8=left+side, 9=right+side, 10=mid+side
    } else {
        ch_assign = (uint8_t)(nch - 1); // independent
    }
    bw.write_bits(ch_assign, 4);

    // Sample size / BPS (3 bits) + reserved (1 bit)
    bw.write_bits(encode_bps(bps), 3);
    bw.write_bits(0, 1);

    // Now byte-aligned: write UTF-8 coded sample number
    bw.write_utf8(sample_number);

    // Optional block-size trailing bytes
    if (bs_extra_bits > 0) bw.write_bits(bs_extra_val, bs_extra_bits);

    // Optional sample-rate trailing bytes
    if (sr_extra_bits > 0) bw.write_bits(sr_extra_val, sr_extra_bits);

    // CRC-8 of header (from sync up to, not including, CRC-8 byte)
    size_t hdr_end = bw.byte_size();
    bw.write_bits(bw.crc8(frame_start, hdr_end), 8);

    // --- Subframes ---------------------------------------------------------
    for (uint32_t c = 0; c < nch; ++c) {
        if ((int)c == side_ch && bps == 32) {
            write_subframe(bw, params.subframes[c], side64.data(), bsize, bps_ch[c]);
        } else if ((int)c == side_ch) {
            write_subframe(bw, params.subframes[c], side32.data(), bsize, bps_ch[c]);
        } else if ((int)c == mid_ch) {
            write_subframe(bw, params.subframes[c], mid.data(), bsize, bps_ch[c]);
        } else {
            write_subframe(bw, params.subframes[c], &pcm_data[c][sample_number], bsize, bps_ch[c]);
        }
    }

    // --- Frame footer ------------------------------------------------------
    bw.align();   // zero-pad to byte boundary
    size_t crc_end = bw.byte_size();
    uint16_t crc16 = bw.crc16(frame_start, crc_end);
    bw.write_bits(crc16 >> 8,   8);
    bw.write_bits(crc16 & 0xFF, 8);

    return bw.buffer();
}

// ============================================================
// Subframe serialization
// ============================================================

template <typename SampleT>
static void write_subframe_impl(
    BitWriter&            bw,
    const SubframeParams& sp,
    const SampleT*        samples,
    uint32_t              bsize,
    uint32_t              ch_bps,
    void (*write_res)(BitWriter&, const SubframeParams&, const int32_t*, uint32_t, int))
{
    const int    w    = sp.wasted_bits;
    const uint32_t eff = ch_bps - (uint32_t)w;   // effective bps for payload

    // subframe header: 0 | type[6] | wasted_bits_flag[+value]
    bw.write_bits(0, 1);

    switch (sp.mode) {
        case 0: bw.write_bits(0x00, 6); break;                        // constant
        case 1: bw.write_bits(0x01, 6); break;                        // verbatim
        case 2: bw.write_bits(0x08 | sp.order, 6); break;             // fixed
        case 3: bw.write_bits(0x20 | (sp.order - 1), 6); break;       // lpc
        default: break;
    }

    if (w == 0) {
        bw.write_bits(0, 1);
    } else {
        bw.write_bits(1, 1);
        bw.write_unary((uint32_t)(w - 1));
    }

    if (sp.mode == 0) {
        bw.write_signed_bits((int64_t)(samples[0] >> w), (int)eff);
        return;
    }

    if (sp.mode == 1) {
        for (uint32_t i = 0; i < bsize; ++i)
            bw.write_signed_bits((int64_t)(samples[i] >> w), (int)eff);
        return;
    }

    // fixed and lpc share warm-up samples
    for (int i = 0; i < sp.order; ++i)
        bw.write_signed_bits((int64_t)(samples[i] >> w), (int)eff);

    std::vector<int32_t> residuals(bsize, 0);

    if (sp.mode == 2) {
        for (uint32_t i = (uint32_t)sp.order; i < bsize; ++i) {
            const int64_t s  = (int64_t)(samples[i]     >> w);
            const int64_t s1 = (i > 0) ? (int64_t)(samples[i - 1] >> w) : 0;
            const int64_t s2 = (i > 1) ? (int64_t)(samples[i - 2] >> w) : 0;
            const int64_t s3 = (i > 2) ? (int64_t)(samples[i - 3] >> w) : 0;
            const int64_t s4 = (i > 3) ? (int64_t)(samples[i - 4] >> w) : 0;
            int64_t r = 0;
            switch (sp.order) {
                case 0: r = s; break;
                case 1: r = s - s1; break;
                case 2: r = s - 2 * s1 + s2; break;
                case 3: r = s - 3 * s1 + 3 * s2 - s3; break;
                case 4: r = s - 4 * s1 + 6 * s2 - 4 * s3 + s4; break;
                default: break;
            }
            assert(r > std::numeric_limits<int32_t>::min()
                && r <= std::numeric_limits<int32_t>::max());
            residuals[i] = (int32_t)r;
        }
    } else {
        bw.write_bits((uint64_t)(sp.lpc_precision - 1), 4);
        bw.write_signed_bits(sp.lpc_shift, 5);
        for (int i = 0; i < sp.order; ++i)
            bw.write_signed_bits(sp.q_coeffs[i], sp.lpc_precision);

        for (uint32_t i = (uint32_t)sp.order; i < bsize; ++i) {
            const int64_t s = (int64_t)(samples[i] >> w);
            int64_t pred = 0;
            for (int j = 0; j < sp.order; ++j)
                pred += (int64_t)sp.q_coeffs[j] * (int64_t)(samples[i - 1 - j] >> w);
            const int64_t r = s - (pred >> sp.lpc_shift);
            assert(r > std::numeric_limits<int32_t>::min()
                && r <= std::numeric_limits<int32_t>::max());
            residuals[i] = (int32_t)r;
        }
    }

    write_res(bw, sp, residuals.data(), bsize, sp.order);
}

void FrameWriter::write_subframe(
    BitWriter&            bw,
    const SubframeParams& sp,
    const int32_t*        samples,
    uint32_t              bsize,
    uint32_t              ch_bps)
{
    write_subframe_impl(bw, sp, samples, bsize, ch_bps, &FrameWriter::write_residual);
}

void FrameWriter::write_subframe(
    BitWriter&            bw,
    const SubframeParams& sp,
    const int64_t*        samples,
    uint32_t              bsize,
    uint32_t              ch_bps)
{
    write_subframe_impl(bw, sp, samples, bsize, ch_bps, &FrameWriter::write_residual);
}

// ============================================================
// Rice-partitioned residual
// ============================================================

void FrameWriter::write_residual(
    BitWriter&            bw,
    const SubframeParams& sp,
    const int32_t*        residuals,
    uint32_t              bsize,
    int                   order)
{
    // Coding method 0 = PARTITIONED_RICE (4-bit parameters, k ≤ 14),
    // 1 = PARTITIONED_RICE2 (5-bit parameters, k ≤ 30) — the optimizer picks
    // per subframe; RICE2 pays one extra bit per partition and only wins when
    // residuals want k > 14 (high-bps content).
    const int  plen = sp.rice_method ? 5 : 4;
    const int  esc  = sp.rice_method ? 31 : 15;
    bw.write_bits((uint64_t)sp.rice_method, 2);
    bw.write_bits((uint64_t)sp.rice_partition_order, 4);

    uint32_t num_parts = 1u << sp.rice_partition_order;
    uint32_t p_size    = bsize / num_parts;

    for (uint32_t p = 0; p < num_parts; ++p) {
        int      raw_k = sp.rice_k[p];
        int      k     = raw_k & 0xFF;
        uint32_t start = p * p_size;
        uint32_t end   = start + p_size;
        uint32_t first = std::max(start, (uint32_t)order); // skip warm-up in partition 0

        if (k < esc) {
            // Normal Rice coding
            bw.write_bits((uint64_t)k, plen);
            for (uint32_t i = first; i < end; ++i)
                bw.write_rice_sample(residuals[i], k);
        } else {
            // Escape code: verbatim residuals.
            // The escape_bps is stored in the upper bits of raw_k (see optimizer.cpp).
            int escape_bps = raw_k >> 8;
            if (escape_bps < 1)  escape_bps = 1;  // libFLAC before 1.4.0 can't decode a width of 0
            if (escape_bps > 31) escape_bps = 31; // 5-bit bps field holds 0..31
            bw.write_bits((uint64_t)esc, plen);      // escape marker
            bw.write_bits((uint64_t)escape_bps, 5);  // 5-bit bits-per-sample
            for (uint32_t i = first; i < end; ++i)
                bw.write_signed_bits(residuals[i], escape_bps);
        }
    }
}

// ============================================================
// STREAMINFO block builder
// ============================================================

std::vector<uint8_t> FrameWriter::make_streaminfo_block(
    bool     is_last,
    uint32_t min_bs,  uint32_t max_bs,
    uint32_t min_frm, uint32_t max_frm,
    uint32_t sr, uint32_t channels, uint32_t bps,
    uint64_t total_samples,
    const uint8_t* md5)
{
    BitWriter bw;

    // 4-byte metadata block header
    bw.write_bits((uint64_t)(is_last ? 1 : 0), 1);
    bw.write_bits(0u, 7); // block type = STREAMINFO
    bw.write_bits(34u, 24); // STREAMINFO payload is always 34 bytes

    // 34-byte STREAMINFO payload
    // the last block can have fewer than 16 samples, but these fields can't say so
    bw.write_bits(std::max(min_bs, 16u), 16);
    bw.write_bits(std::max(max_bs, 16u), 16);
    bw.write_bits(min_frm,      24);
    bw.write_bits(max_frm,      24);
    bw.write_bits(sr,           20);
    bw.write_bits(channels - 1,  3);
    bw.write_bits(bps - 1,       5);
    bw.write_bits(total_samples, 36);

    // 16-byte MD5 signature (all-zeros = "not set" per spec)
    if (md5) {
        for (int i = 0; i < 16; ++i) bw.write_bits(md5[i], 8);
    } else {
        for (int i = 0; i < 16; ++i) bw.write_bits(0u, 8);
    }

    return bw.buffer(); // 38 bytes total
}

} // namespace flacoutcpp
