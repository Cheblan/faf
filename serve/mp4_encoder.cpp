#include "serve/mp4_encoder.hpp"

// The FFmpeg headers in this toolchain ship without extern "C" guards, so including them from C++
// would declare the API with C++ linkage and the references would not match the C symbols in the
// shared libs. Wrap them; the glibc system headers they pull in carry their own extern "C" guards,
// so nesting is harmless.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}  // extern "C"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace strix {
namespace {

[[noreturn]] void mp4_fail(const char *what, int av_err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(av_err, buf, sizeof(buf));
    throw std::runtime_error(std::string("mp4 encode: ") + what + ": " + buf);
}

}  // namespace

std::vector<uint8_t> encode_mp4(const Mp4Input &in) {
    if (in.width <= 0 || in.height <= 0 || in.n_frames <= 0)
        throw std::runtime_error("mp4 encode: width/height/n_frames must be positive");
    if (in.width % 2 != 0 || in.height % 2 != 0)
        throw std::runtime_error("mp4 encode: width and height must be even for yuv420p");
    if (in.rgb.size() != (size_t)in.n_frames * (size_t)in.width * (size_t)in.height * 3)
        throw std::runtime_error("mp4 encode: rgb buffer size does not match n_frames*width*height*3");
    if (in.channels < 1 || in.sample_rate <= 0)
        throw std::runtime_error("mp4 encode: bad audio parameters");

    const int fps = std::max(1, (int)std::lround(in.fps));

    // ---- output context: the MP4 muxer. Look it up by short name, falling back to a filename hint.
    const AVOutputFormat *ofmt = av_guess_format("mp4", nullptr, nullptr);
    if (!ofmt) ofmt = av_guess_format(nullptr, "video.mp4", nullptr);
    if (!ofmt) throw std::runtime_error("mp4 encode: no mp4 muxer available");
    AVFormatContext *fmt = nullptr;
    if (int ret = avformat_alloc_output_context2(&fmt, ofmt, nullptr, nullptr); ret < 0)
        mp4_fail("alloc output context", ret);

    AVCodecContext *vctx = nullptr, *actx = nullptr;
    AVStream *vstream = nullptr, *astream = nullptr;
    SwsContext *sws = nullptr;
    AVFrame *vframe = nullptr, *aframe = nullptr;
    AVPacket *pkt = nullptr;
    char tmpl[] = "/tmp/faf_mp4_XXXXXX";
    bool tmp_created = false;
    auto cleanup = [&] {
        if (sws) sws_freeContext(sws);
        if (vframe) av_frame_free(&vframe);
        if (aframe) av_frame_free(&aframe);
        if (pkt) av_packet_free(&pkt);
        if (vctx) avcodec_free_context(&vctx);
        if (actx) avcodec_free_context(&actx);
        if (fmt) {
            if (fmt->pb) avio_closep(&fmt->pb);
            avformat_free_context(fmt);
        }
        if (tmp_created) std::remove(tmpl);
    };

    // ---- video stream: h264 (libx264 preferred), yuv420p, no B-frames.
    const AVCodec *vcodec = avcodec_find_encoder_by_name("libx264");
    if (!vcodec) vcodec = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!vcodec) { cleanup(); throw std::runtime_error("mp4 encode: no h264 encoder available"); }
    vctx = avcodec_alloc_context3(vcodec);
    if (!vctx) { cleanup(); throw std::runtime_error("mp4 encode: alloc video codec context"); }
    vctx->width = in.width;
    vctx->height = in.height;
    vctx->pix_fmt = AV_PIX_FMT_YUV420P;
    vctx->time_base = {1, fps};
    vctx->gop_size = fps * 2;
    vctx->max_b_frames = 0;
    vctx->bit_rate = (int64_t)in.width * in.height * fps;  // ~1 bpp hint; x264 crf governs quality
    {
        AVDictionary *o = nullptr;
        av_dict_set(&o, "preset", "medium", 0);
        av_dict_set(&o, "crf", "23", 0);
        const int ret = avcodec_open2(vctx, vcodec, &o);
        av_dict_free(&o);
        if (ret < 0) { cleanup(); mp4_fail("open h264 encoder", ret); }
    }
    if (!(vstream = avformat_new_stream(fmt, nullptr))) { cleanup(); throw std::runtime_error("mp4 encode: new video stream"); }
    avcodec_parameters_from_context(vstream->codecpar, vctx);
    vstream->time_base = vctx->time_base;

    // ---- audio stream: AAC, float planar input.
    const AVCodec *acodec = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!acodec) { cleanup(); throw std::runtime_error("mp4 encode: no aac encoder available"); }
    actx = avcodec_alloc_context3(acodec);
    if (!actx) { cleanup(); throw std::runtime_error("mp4 encode: alloc audio codec context"); }
    actx->sample_rate = in.sample_rate;
    av_channel_layout_default(&actx->ch_layout, in.channels);
    actx->sample_fmt = AV_SAMPLE_FMT_FLTP;
    actx->time_base = {1, in.sample_rate};
    actx->bit_rate = (int64_t)in.channels * 96000;  // ~96 kbps/channel
    if (int ret = avcodec_open2(actx, acodec, nullptr); ret < 0) { cleanup(); mp4_fail("open aac encoder", ret); }
    if (!(astream = avformat_new_stream(fmt, nullptr))) { cleanup(); throw std::runtime_error("mp4 encode: new audio stream"); }
    avcodec_parameters_from_context(astream->codecpar, actx);
    astream->time_base = actx->time_base;

    // ---- mux to a temp file (the most version-robust output path), read it back at the end.
    const int fd = mkstemp(tmpl);
    if (fd < 0) { cleanup(); throw std::runtime_error("mp4 encode: mkstemp failed"); }
    tmp_created = true;
    close(fd);
    AVIOContext *avio = nullptr;
    if (int ret = avio_open(&avio, tmpl, AVIO_FLAG_WRITE); ret < 0) { cleanup(); mp4_fail("open output file", ret); }
    fmt->pb = avio;
    if (int ret = avformat_write_header(fmt, nullptr); ret < 0) { cleanup(); mp4_fail("write header", ret); }

    // ---- video: rgb24 -> yuv420p (swscale) -> h264.
    if (!(sws = sws_getContext(in.width, in.height, AV_PIX_FMT_RGB24, in.width, in.height, AV_PIX_FMT_YUV420P,
                               SWS_BILINEAR, nullptr, nullptr, nullptr))) {
        cleanup();
        throw std::runtime_error("mp4 encode: sws_getContext failed");
    }
    if (!(vframe = av_frame_alloc())) { cleanup(); throw std::runtime_error("mp4 encode: alloc video frame"); }
    vframe->format = AV_PIX_FMT_YUV420P;
    vframe->width = in.width;
    vframe->height = in.height;
    av_frame_get_buffer(vframe, 32);
    const uint8_t *src_slice[1];
    int src_stride[1] = {in.width * 3};
    if (!(pkt = av_packet_alloc())) { cleanup(); throw std::runtime_error("mp4 encode: alloc packet"); }
    for (int i = 0; i < in.n_frames; i++) {
        src_slice[0] = in.rgb.data() + (size_t)i * (size_t)in.width * (size_t)in.height * 3;
        vframe->pts = i;
        sws_scale(sws, src_slice, src_stride, 0, in.height, vframe->data, vframe->linesize);
        if (int ret = avcodec_send_frame(vctx, vframe); ret < 0) { cleanup(); mp4_fail("send video frame", ret); }
        while (avcodec_receive_packet(vctx, pkt) == 0) {
            av_packet_rescale_ts(pkt, vctx->time_base, vstream->time_base);
            pkt->stream_index = vstream->index;
            if (int ret = av_interleaved_write_frame(fmt, pkt); ret < 0) { cleanup(); mp4_fail("write video packet", ret); }
            av_packet_unref(pkt);
        }
    }
    avcodec_send_frame(vctx, nullptr);  // flush the encoder
    while (avcodec_receive_packet(vctx, pkt) == 0) {
        av_packet_rescale_ts(pkt, vctx->time_base, vstream->time_base);
        pkt->stream_index = vstream->index;
        if (int ret = av_interleaved_write_frame(fmt, pkt); ret < 0) { cleanup(); mp4_fail("flush video packet", ret); }
        av_packet_unref(pkt);
    }

    // ---- audio: interleaved 16-bit -> float planar -> AAC, in encoder-frame-sized chunks.
    {
        const int fs = actx->frame_size > 0 ? actx->frame_size : 1024;
        const size_t total = in.pcm.size() / (size_t)in.channels;  // samples per channel
        if (!(aframe = av_frame_alloc())) { cleanup(); throw std::runtime_error("mp4 encode: alloc audio frame"); }
        aframe->format = AV_SAMPLE_FMT_FLTP;
        aframe->sample_rate = in.sample_rate;
        av_channel_layout_copy(&aframe->ch_layout, &actx->ch_layout);
        aframe->nb_samples = fs;
        av_frame_get_buffer(aframe, 0);
        int64_t pts = 0;
        size_t off = 0;
        while (off < total) {
            const int nb = (int)std::min((size_t)fs, total - off);
            aframe->nb_samples = nb;
            aframe->pts = pts;
            for (int ch = 0; ch < in.channels; ch++) {
                float *plane = reinterpret_cast<float *>(aframe->extended_data[ch]);
                for (int s = 0; s < nb; s++)
                    plane[s] = in.pcm[(off + (size_t)s) * (size_t)in.channels + (size_t)ch] / 32768.0f;
            }
            if (int ret = avcodec_send_frame(actx, aframe); ret < 0) { cleanup(); mp4_fail("send audio frame", ret); }
            while (avcodec_receive_packet(actx, pkt) == 0) {
                av_packet_rescale_ts(pkt, actx->time_base, astream->time_base);
                pkt->stream_index = astream->index;
                if (int ret = av_interleaved_write_frame(fmt, pkt); ret < 0) { cleanup(); mp4_fail("write audio packet", ret); }
                av_packet_unref(pkt);
            }
            pts += nb;
            off += (size_t)nb;
        }
        avcodec_send_frame(actx, nullptr);  // flush
        while (avcodec_receive_packet(actx, pkt) == 0) {
            av_packet_rescale_ts(pkt, actx->time_base, astream->time_base);
            pkt->stream_index = astream->index;
            if (int ret = av_interleaved_write_frame(fmt, pkt); ret < 0) { cleanup(); mp4_fail("flush audio packet", ret); }
            av_packet_unref(pkt);
        }
    }

    if (int ret = av_write_trailer(fmt); ret < 0) { cleanup(); mp4_fail("write trailer", ret); }
    // Flush + close the muxer output, then read the temp file back BEFORE cleanup() removes it.
    avio_closep(&fmt->pb);
    fmt->pb = nullptr;
    std::vector<uint8_t> out;
    if (std::FILE *f = std::fopen(tmpl, "rb")) {
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz > 0) {
            out.resize((size_t)sz);
            if (std::fread(out.data(), 1, (size_t)sz, f) != (size_t)sz) out.clear();
        }
        std::fclose(f);
    }
    cleanup();  // frees the libav resources + removes the temp file
    if (out.empty()) throw std::runtime_error("mp4 encode: produced no output");
    return out;
}

}  // namespace strix
