#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct SplatAvfWriter {
    void *writer;   // Retained AVAssetWriter * via CFBridgingRetain.
    void *input;    // Retained AVAssetWriterInput * via CFBridgingRetain.
    void *adaptor;  // Retained AVAssetWriterInputPixelBufferAdaptor * via CFBridgingRetain.
    uint32_t width;
    uint32_t height;
    uint32_t fps;
    int64_t frame_index;
    bool finished;
} SplatAvfWriter;

static void copy_err(char *err_buf, size_t err_buf_len, NSString *msg) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    const char *utf8 = msg ? [msg UTF8String] : NULL;
    if (!utf8 || utf8[0] == '\0') {
        utf8 = "unknown AVFoundation error";
    }
    snprintf(err_buf, err_buf_len, "%s", utf8);
}

static NSString *exception_message(NSException *ex) {
    if (!ex) {
        return @"Objective-C exception";
    }
    if (ex.reason && ex.reason.length > 0) {
        return [NSString stringWithFormat:@"%@: %@", ex.name ?: @"NSException", ex.reason];
    }
    return ex.name ?: @"NSException";
}

static NSArray<AVAssetTrack *> *load_video_tracks(AVURLAsset *asset, NSError **out_err) {
    if (@available(macOS 12.0, *)) {
        __block NSArray<AVAssetTrack *> *loaded = nil;
        __block NSError *load_err = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo
                     completionHandler:^(NSArray<AVAssetTrack *> * _Nullable tracks,
                                         NSError * _Nullable err) {
                         loaded = tracks;
                         load_err = err;
                         dispatch_semaphore_signal(sem);
                     }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (out_err) {
            *out_err = load_err;
        }
        return loaded;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        return [asset tracksWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic pop
    }
}

SplatAvfWriter *splat_avf_writer_create(
    const char *path_utf8,
    uint32_t width,
    uint32_t height,
    uint32_t fps,
    uint32_t bitrate,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        @try {
            if (!path_utf8) {
                copy_err(err_buf, err_buf_len, @"null output path");
                return NULL;
            }
            if (width < 2 || height < 2 || (width % 2) != 0 || (height % 2) != 0) {
                copy_err(err_buf, err_buf_len,
                         [NSString stringWithFormat:@"video dimensions must be even and >= 2, got %ux%u",
                                                    width, height]);
                return NULL;
            }
            if (fps == 0 || fps > (uint32_t)INT32_MAX || bitrate == 0) {
                copy_err(err_buf, err_buf_len, @"fps and bitrate must be valid positive integers");
                return NULL;
            }

            NSString *path = [NSString stringWithUTF8String:path_utf8];
            if (!path || path.length == 0) {
                copy_err(err_buf, err_buf_len, @"invalid UTF-8 output path");
                return NULL;
            }
            NSURL *outputURL = [NSURL fileURLWithPath:path];

            NSFileManager *fm = [NSFileManager defaultManager];
            if ([fm fileExistsAtPath:path]) {
                NSError *rmErr = nil;
                if (![fm removeItemAtURL:outputURL error:&rmErr]) {
                    copy_err(err_buf, err_buf_len,
                             rmErr.localizedDescription ?: @"failed to remove existing temp mp4");
                    return NULL;
                }
            }

            NSError *writerErr = nil;
            AVAssetWriter *writer = [AVAssetWriter assetWriterWithURL:outputURL
                                                             fileType:AVFileTypeMPEG4
                                                                error:&writerErr];
            if (!writer) {
                copy_err(err_buf, err_buf_len,
                         writerErr.localizedDescription ?: @"AVAssetWriter initialization failed");
                return NULL;
            }

            NSDictionary *compressionProps = @{
                AVVideoAverageBitRateKey : @(bitrate),
                AVVideoProfileLevelKey : AVVideoProfileLevelH264HighAutoLevel,
                AVVideoMaxKeyFrameIntervalKey : @(fps),
            };
            NSDictionary *videoSettings = @{
                AVVideoCodecKey : AVVideoCodecTypeH264,
                AVVideoWidthKey : @(width),
                AVVideoHeightKey : @(height),
                AVVideoCompressionPropertiesKey : compressionProps,
            };

            AVAssetWriterInput *input =
                [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                   outputSettings:videoSettings];
            if (!input) {
                copy_err(err_buf, err_buf_len, @"failed to create AVAssetWriterInput");
                return NULL;
            }
            input.expectsMediaDataInRealTime = NO;

            if (![writer canAddInput:input]) {
                copy_err(err_buf, err_buf_len, @"AVAssetWriter cannot add H.264 video input");
                return NULL;
            }
            [writer addInput:input];

            NSDictionary *pixelBufferAttrs = @{
                (NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
                (NSString *)kCVPixelBufferWidthKey : @(width),
                (NSString *)kCVPixelBufferHeightKey : @(height),
            };
            AVAssetWriterInputPixelBufferAdaptor *adaptor =
                [AVAssetWriterInputPixelBufferAdaptor
                    assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                               sourcePixelBufferAttributes:pixelBufferAttrs];
            if (!adaptor) {
                copy_err(err_buf, err_buf_len, @"failed to create AVAssetWriterInputPixelBufferAdaptor");
                return NULL;
            }

            if (![writer startWriting]) {
                copy_err(err_buf, err_buf_len,
                         writer.error.localizedDescription ?: @"AVAssetWriter startWriting failed");
                return NULL;
            }
            [writer startSessionAtSourceTime:kCMTimeZero];
            if (writer.status == AVAssetWriterStatusFailed) {
                copy_err(err_buf, err_buf_len,
                         writer.error.localizedDescription ?: @"AVAssetWriter failed starting session");
                return NULL;
            }

            SplatAvfWriter *state = calloc(1, sizeof(SplatAvfWriter));
            if (!state) {
                [writer cancelWriting];
                copy_err(err_buf, err_buf_len, @"out of memory allocating SplatAvfWriter");
                return NULL;
            }
            state->writer = (void *)CFBridgingRetain(writer);
            state->input = (void *)CFBridgingRetain(input);
            state->adaptor = (void *)CFBridgingRetain(adaptor);
            state->width = width;
            state->height = height;
            state->fps = fps;
            state->frame_index = 0;
            state->finished = false;
            return state;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_buf_len, exception_message(ex));
            return NULL;
        }
    }
}

int splat_avf_writer_write_rgba(
    SplatAvfWriter *state,
    const uint8_t *rgba,
    size_t rgba_len,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        @try {
            if (!state || !state->writer || !state->input || !state->adaptor) {
                copy_err(err_buf, err_buf_len, @"null AVFoundation writer");
                return -1;
            }
            if (state->finished) {
                copy_err(err_buf, err_buf_len, @"AVFoundation writer already finalized");
                return -1;
            }
            if (!rgba) {
                copy_err(err_buf, err_buf_len, @"null RGBA frame buffer");
                return -1;
            }

            size_t px_count = 0;
            size_t expected_len = 0;
            if (__builtin_mul_overflow((size_t)state->width, (size_t)state->height, &px_count) ||
                __builtin_mul_overflow(px_count, (size_t)4, &expected_len)) {
                copy_err(err_buf, err_buf_len, @"frame byte size overflow");
                return -1;
            }
            if (rgba_len != expected_len) {
                copy_err(err_buf, err_buf_len,
                         [NSString stringWithFormat:@"expected %zu RGBA bytes, got %zu",
                                                    expected_len, rgba_len]);
                return -1;
            }

            AVAssetWriter *writer = (__bridge AVAssetWriter *)state->writer;
            AVAssetWriterInput *input = (__bridge AVAssetWriterInput *)state->input;
            AVAssetWriterInputPixelBufferAdaptor *adaptor =
                (__bridge AVAssetWriterInputPixelBufferAdaptor *)state->adaptor;

            const int max_wait_ms = 10000;
            int waited_ms = 0;
            while (!input.isReadyForMoreMediaData) {
                if (writer.status != AVAssetWriterStatusWriting) {
                    copy_err(err_buf, err_buf_len,
                             writer.error.localizedDescription ?: @"AVAssetWriter failed while waiting");
                    return -1;
                }
                if (waited_ms >= max_wait_ms) {
                    copy_err(err_buf, err_buf_len, @"timed out waiting for AVAssetWriterInput readiness");
                    return -1;
                }
                [NSThread sleepForTimeInterval:0.001];
                waited_ms += 1;
            }

            if (writer.status != AVAssetWriterStatusWriting) {
                copy_err(err_buf, err_buf_len,
                         writer.error.localizedDescription ?: @"AVAssetWriter is not writing");
                return -1;
            }

            CVPixelBufferRef pb = NULL;
            CVReturn cvStatus = kCVReturnSuccess;
            if (adaptor.pixelBufferPool != NULL) {
                cvStatus = CVPixelBufferPoolCreatePixelBuffer(
                    kCFAllocatorDefault, adaptor.pixelBufferPool, &pb);
            } else {
                NSDictionary *fallbackAttrs = @{
                    (NSString *)kCVPixelBufferCGImageCompatibilityKey : @YES,
                    (NSString *)kCVPixelBufferCGBitmapContextCompatibilityKey : @YES,
                };
                cvStatus = CVPixelBufferCreate(
                    kCFAllocatorDefault,
                    state->width,
                    state->height,
                    kCVPixelFormatType_32BGRA,
                    (__bridge CFDictionaryRef)fallbackAttrs,
                    &pb);
            }
            if (cvStatus != kCVReturnSuccess || pb == NULL) {
                copy_err(err_buf, err_buf_len,
                         [NSString stringWithFormat:@"failed to allocate CVPixelBuffer (%d)",
                                                    (int)cvStatus]);
                return -1;
            }

            CVReturn lockStatus = CVPixelBufferLockBaseAddress(pb, 0);
            if (lockStatus != kCVReturnSuccess) {
                CVPixelBufferRelease(pb);
                copy_err(err_buf, err_buf_len,
                         [NSString stringWithFormat:@"CVPixelBufferLockBaseAddress failed (%d)",
                                                    (int)lockStatus]);
                return -1;
            }

            uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
            size_t dst_stride = CVPixelBufferGetBytesPerRow(pb);
            size_t row_bytes = (size_t)state->width * 4;
            if (!base || dst_stride < row_bytes) {
                CVPixelBufferUnlockBaseAddress(pb, 0);
                CVPixelBufferRelease(pb);
                copy_err(err_buf, err_buf_len, @"invalid CVPixelBuffer base address or stride");
                return -1;
            }

            for (uint32_t y = 0; y < state->height; y++) {
                const uint8_t *src_row = rgba + (size_t)y * row_bytes;
                uint8_t *dst_row = base + (size_t)y * dst_stride;
                for (uint32_t x = 0; x < state->width; x++) {
                    const uint8_t *src = src_row + (size_t)x * 4;
                    uint8_t *dst = dst_row + (size_t)x * 4;
                    // Top-down RGBA8 -> kCVPixelFormatType_32BGRA.
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = 255;
                }
            }

            CVPixelBufferUnlockBaseAddress(pb, 0);

            CMTime pts = CMTimeMake(state->frame_index, (int32_t)state->fps);
            BOOL ok = [adaptor appendPixelBuffer:pb withPresentationTime:pts];
            CVPixelBufferRelease(pb);

            if (!ok) {
                copy_err(err_buf, err_buf_len,
                         writer.error.localizedDescription ?: @"appendPixelBuffer failed");
                return -1;
            }

            state->frame_index += 1;
            return 0;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_buf_len, exception_message(ex));
            return -1;
        }
    }
}

int splat_avf_writer_finish(
    SplatAvfWriter *state,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        @try {
            if (!state || !state->writer || !state->input) {
                copy_err(err_buf, err_buf_len, @"null AVFoundation writer");
                return -1;
            }
            if (state->finished) {
                copy_err(err_buf, err_buf_len, @"AVFoundation writer already finalized");
                return -1;
            }
            state->finished = true;

            AVAssetWriter *writer = (__bridge AVAssetWriter *)state->writer;
            AVAssetWriterInput *input = (__bridge AVAssetWriterInput *)state->input;

            [input markAsFinished];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

            if (writer.status != AVAssetWriterStatusCompleted) {
                copy_err(err_buf, err_buf_len,
                         writer.error.localizedDescription ?: @"AVAssetWriter finishWriting failed");
                return -1;
            }
            return 0;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_buf_len, exception_message(ex));
            return -1;
        }
    }
}

void splat_avf_writer_destroy(SplatAvfWriter *state) {
    if (!state) {
        return;
    }
    @autoreleasepool {
        @try {
            AVAssetWriter *writer = (__bridge AVAssetWriter *)state->writer;
            if (!state->finished && writer && writer.status == AVAssetWriterStatusWriting) {
                [writer cancelWriting];
            }
        } @catch (NSException *ex) {
            (void)ex;
        }
        if (state->adaptor) {
            CFBridgingRelease(state->adaptor);
            state->adaptor = NULL;
        }
        if (state->input) {
            CFBridgingRelease(state->input);
            state->input = NULL;
        }
        if (state->writer) {
            CFBridgingRelease(state->writer);
            state->writer = NULL;
        }
        free(state);
    }
}

int splat_avf_decode_first_frame_rgba(
    const char *path_utf8,
    uint8_t *out_rgba,
    size_t out_rgba_len,
    uint32_t *out_w,
    uint32_t *out_h,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        @try {
            if (!path_utf8 || !out_rgba || !out_w || !out_h) {
                copy_err(err_buf, err_buf_len, @"null argument to splat_avf_decode_first_frame_rgba");
                return -1;
            }
            NSString *path = [NSString stringWithUTF8String:path_utf8];
            if (!path || path.length == 0) {
                copy_err(err_buf, err_buf_len, @"invalid UTF-8 input path");
                return -1;
            }
            NSURL *url = [NSURL fileURLWithPath:path];
            AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:nil];

            NSError *tracksErr = nil;
            NSArray<AVAssetTrack *> *tracks = load_video_tracks(asset, &tracksErr);
            if (!tracks || tracks.count == 0) {
                copy_err(err_buf, err_buf_len,
                         tracksErr.localizedDescription ?: @"no video track found in mp4");
                return -1;
            }
            AVAssetTrack *videoTrack = tracks[0];

            NSError *readerErr = nil;
            AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&readerErr];
            if (!reader) {
                copy_err(err_buf, err_buf_len,
                         readerErr.localizedDescription ?: @"AVAssetReader initialization failed");
                return -1;
            }

            NSDictionary *outputSettings = @{
                (NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            };
            AVAssetReaderTrackOutput *trackOutput =
                [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:videoTrack
                                                           outputSettings:outputSettings];
            trackOutput.alwaysCopiesSampleData = NO;
            if (![reader canAddOutput:trackOutput]) {
                copy_err(err_buf, err_buf_len, @"AVAssetReader cannot add track output");
                return -1;
            }
            [reader addOutput:trackOutput];

            if (![reader startReading]) {
                copy_err(err_buf, err_buf_len,
                         reader.error.localizedDescription ?: @"AVAssetReader startReading failed");
                return -1;
            }

            CMSampleBufferRef sample = NULL;
            while (reader.status == AVAssetReaderStatusReading) {
                CMSampleBufferRef next = [trackOutput copyNextSampleBuffer];
                if (!next) {
                    break;
                }
                if (CMSampleBufferGetImageBuffer(next) != NULL) {
                    sample = next;
                    break;
                }
                CFRelease(next);
            }

            if (!sample) {
                [reader cancelReading];
                copy_err(err_buf, err_buf_len,
                         reader.error.localizedDescription ?: @"failed to decode first video frame");
                return -1;
            }

            CVImageBufferRef img = CMSampleBufferGetImageBuffer(sample);
            CVReturn lockStatus = CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            if (lockStatus != kCVReturnSuccess) {
                CFRelease(sample);
                [reader cancelReading];
                copy_err(err_buf, err_buf_len, @"CVPixelBufferLockBaseAddress failed during decode");
                return -1;
            }

            size_t width = CVPixelBufferGetWidth(img);
            size_t height = CVPixelBufferGetHeight(img);
            size_t src_stride = CVPixelBufferGetBytesPerRow(img);
            const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(img);

            size_t px_count = 0;
            size_t needed = 0;
            size_t row_bytes = 0;
            if (width > UINT32_MAX || height > UINT32_MAX ||
                __builtin_mul_overflow(width, height, &px_count) ||
                __builtin_mul_overflow(px_count, (size_t)4, &needed) ||
                __builtin_mul_overflow(width, (size_t)4, &row_bytes) ||
                !base || src_stride < row_bytes || out_rgba_len < needed) {
                CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
                CFRelease(sample);
                [reader cancelReading];
                copy_err(err_buf, err_buf_len, @"decoded frame buffer size or stride invalid");
                return -1;
            }

            for (size_t y = 0; y < height; y++) {
                const uint8_t *src_row = base + y * src_stride;
                uint8_t *dst_row = out_rgba + y * row_bytes;
                for (size_t x = 0; x < width; x++) {
                    const uint8_t *src = src_row + x * 4;
                    uint8_t *dst = dst_row + x * 4;
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = src[3];
                }
            }

            *out_w = (uint32_t)width;
            *out_h = (uint32_t)height;

            CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            CFRelease(sample);
            [reader cancelReading];
            return 0;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_buf_len, exception_message(ex));
            return -1;
        }
    }
}
