#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void copy_err(char *err_buf, size_t err_len, NSString *msg) {
    if (!err_buf || err_len == 0) {
        return;
    }
    const char *utf8 = msg ? [msg UTF8String] : "unknown ImageIO error";
    if (!utf8) {
        utf8 = "unknown ImageIO error";
    }
    snprintf(err_buf, err_len, "%s", utf8);
}

static uint32_t read_orientation(NSDictionary *props) {
    if (!props) {
        return 1;
    }
    id val = props[(__bridge NSString *)kCGImagePropertyOrientation];
    if ([val isKindOfClass:[NSNumber class]]) {
        int o = [(NSNumber *)val intValue];
        if (o >= 1 && o <= 8) {
            return (uint32_t)o;
        }
    }
    id tiff = props[(__bridge NSString *)kCGImagePropertyTIFFDictionary];
    if ([tiff isKindOfClass:[NSDictionary class]]) {
        id tiff_val = ((NSDictionary *)tiff)[(__bridge NSString *)kCGImagePropertyTIFFOrientation];
        if ([tiff_val isKindOfClass:[NSNumber class]]) {
            int o = [(NSNumber *)tiff_val intValue];
            if (o >= 1 && o <= 8) {
                return (uint32_t)o;
            }
        }
    }
    return 1;
}

static void read_exif_focal(NSDictionary *props, double *out_focal_35mm, double *out_focal_mm) {
    *out_focal_35mm = 0.0;
    *out_focal_mm = 0.0;
    if (!props) {
        return;
    }
    id exif = props[(__bridge NSString *)kCGImagePropertyExifDictionary];
    if (![exif isKindOfClass:[NSDictionary class]]) {
        return;
    }
    NSDictionary *exif_dict = (NSDictionary *)exif;
    id f35 = exif_dict[(__bridge NSString *)kCGImagePropertyExifFocalLenIn35mmFilm];
    if ([f35 isKindOfClass:[NSNumber class]]) {
        *out_focal_35mm = [(NSNumber *)f35 doubleValue];
    }
    id fmm = exif_dict[(__bridge NSString *)kCGImagePropertyExifFocalLength];
    if ([fmm isKindOfClass:[NSNumber class]]) {
        *out_focal_mm = [(NSNumber *)fmm doubleValue];
    }
}

static bool extract_raw_dims(CGImageSourceRef src, NSDictionary *props, uint32_t *out_w, uint32_t *out_h) {
    if (props) {
        id w_val = props[(__bridge NSString *)kCGImagePropertyPixelWidth];
        id h_val = props[(__bridge NSString *)kCGImagePropertyPixelHeight];
        if ([w_val isKindOfClass:[NSNumber class]] && [h_val isKindOfClass:[NSNumber class]]) {
            long long w_ll = [(NSNumber *)w_val longLongValue];
            long long h_ll = [(NSNumber *)h_val longLongValue];
            if (w_ll > 0 && h_ll > 0 && w_ll <= UINT32_MAX && h_ll <= UINT32_MAX) {
                *out_w = (uint32_t)w_ll;
                *out_h = (uint32_t)h_ll;
                return true;
            }
        }
    }
    CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    if (!cg_img) {
        return false;
    }
    size_t w = CGImageGetWidth(cg_img);
    size_t h = CGImageGetHeight(cg_img);
    CGImageRelease(cg_img);
    if (w == 0 || h == 0 || w > UINT32_MAX || h > UINT32_MAX) {
        return false;
    }
    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;
    return true;
}

int splat_macos_probe_image(
    const uint8_t *bytes,
    size_t len,
    uint32_t *out_w,
    uint32_t *out_h,
    char *err_buf,
    size_t err_len
) {
    @autoreleasepool {
        @try {
            if (!bytes || len == 0 || !out_w || !out_h) {
                copy_err(err_buf, err_len, @"Empty image buffer or null output pointer");
                return -1;
            }
            CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
                kCFAllocatorDefault,
                bytes,
                (CFIndex)len,
                kCFAllocatorNull
            );
            if (!cf_data) {
                copy_err(err_buf, err_len, @"Failed to wrap image bytes");
                return -1;
            }
            CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, NULL);
            CFRelease(cf_data);
            if (!src) {
                copy_err(err_buf, err_len, @"Unsupported or unreadable image format");
                return -1;
            }
            if (CGImageSourceGetCount(src) == 0) {
                CFRelease(src);
                copy_err(err_buf, err_len, @"Image contains no frames");
                return -1;
            }

            NSDictionary *props = (__bridge_transfer NSDictionary *)CGImageSourceCopyPropertiesAtIndex(
                src,
                0,
                NULL
            );
            uint32_t w = 0;
            uint32_t h = 0;
            bool ok = extract_raw_dims(src, props, &w, &h);
            uint32_t orient = read_orientation(props);
            CFRelease(src);
            if (!ok) {
                copy_err(err_buf, err_len, @"Could not determine image dimensions");
                return -1;
            }
            if (orient >= 5 && orient <= 8) {
                uint32_t tmp = w;
                w = h;
                h = tmp;
            }
            *out_w = w;
            *out_h = h;
            return 0;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_len, [NSString stringWithFormat:@"Objective-C exception: %@", ex.reason]);
            return -1;
        }
    }
}

int splat_macos_decode_image(
    const uint8_t *bytes,
    size_t len,
    uint64_t max_pixels,
    uint8_t **out_rgb,
    uint32_t *out_w,
    uint32_t *out_h,
    uint32_t *out_orientation,
    double *out_focal_35mm,
    double *out_focal_mm,
    char *err_buf,
    size_t err_len
) {
    @autoreleasepool {
        @try {
            if (!bytes || len == 0 || !out_rgb || !out_w || !out_h || !out_orientation ||
                !out_focal_35mm || !out_focal_mm) {
                copy_err(err_buf, err_len, @"Invalid decode arguments");
                return -1;
            }
            *out_rgb = NULL;
            CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
                kCFAllocatorDefault,
                bytes,
                (CFIndex)len,
                kCFAllocatorNull
            );
            if (!cf_data) {
                copy_err(err_buf, err_len, @"Failed to wrap image bytes");
                return -1;
            }
            CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, NULL);
            CFRelease(cf_data);
            if (!src) {
                copy_err(err_buf, err_len, @"Unsupported or unreadable image format");
                return -1;
            }
            if (CGImageSourceGetCount(src) == 0) {
                CFRelease(src);
                copy_err(err_buf, err_len, @"Image contains no frames");
                return -1;
            }

            NSDictionary *props = (__bridge_transfer NSDictionary *)CGImageSourceCopyPropertiesAtIndex(
                src,
                0,
                NULL
            );
            if (props) {
                id w_val = props[(__bridge NSString *)kCGImagePropertyPixelWidth];
                id h_val = props[(__bridge NSString *)kCGImagePropertyPixelHeight];
                if ([w_val isKindOfClass:[NSNumber class]] && [h_val isKindOfClass:[NSNumber class]]) {
                    long long w_ll = [(NSNumber *)w_val longLongValue];
                    long long h_ll = [(NSNumber *)h_val longLongValue];
                    if (w_ll <= 0 || h_ll <= 0) {
                        CFRelease(src);
                        copy_err(err_buf, err_len, @"Image has zero dimensions");
                        return -3;
                    }
                    uint64_t total_px = 0;
                    if (__builtin_mul_overflow((uint64_t)w_ll, (uint64_t)h_ll, &total_px) ||
                        total_px > max_pixels) {
                        CFRelease(src);
                        copy_err(err_buf, err_len, @"Image exceeds pixel limit");
                        return -2;
                    }
                }
            }

            uint32_t orient = read_orientation(props);
            double f35 = 0.0;
            double fmm = 0.0;
            read_exif_focal(props, &f35, &fmm);

            CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
            CFRelease(src);
            if (!cg_img) {
                copy_err(err_buf, err_len, @"Failed to decode image");
                return -1;
            }

            size_t w = CGImageGetWidth(cg_img);
            size_t h = CGImageGetHeight(cg_img);
            if (w == 0 || h == 0 || w > UINT32_MAX || h > UINT32_MAX) {
                CGImageRelease(cg_img);
                copy_err(err_buf, err_len, @"Decoded image has invalid dimensions");
                return -3;
            }
            uint64_t px_count = 0;
            if (__builtin_mul_overflow((uint64_t)w, (uint64_t)h, &px_count) ||
                px_count > max_pixels) {
                CGImageRelease(cg_img);
                copy_err(err_buf, err_len, @"Image exceeds pixel limit");
                return -2;
            }

            size_t rgbx_row_bytes = 0;
            size_t rgbx_bytes = 0;
            size_t rgb_bytes = 0;
            if (__builtin_mul_overflow(w, (size_t)4, &rgbx_row_bytes) ||
                __builtin_mul_overflow(rgbx_row_bytes, h, &rgbx_bytes) ||
                __builtin_mul_overflow((size_t)px_count, (size_t)3, &rgb_bytes)) {
                CGImageRelease(cg_img);
                copy_err(err_buf, err_len, @"Image buffer size overflow");
                return -3;
            }

            uint8_t *rgbx = (uint8_t *)calloc(1, rgbx_bytes);
            if (!rgbx) {
                CGImageRelease(cg_img);
                copy_err(err_buf, err_len, @"Out of memory allocating decode buffer");
                return -3;
            }

            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!cs) {
                cs = CGColorSpaceCreateDeviceRGB();
            }
            CGBitmapInfo bitmap_info =
                (CGBitmapInfo)kCGImageAlphaNoneSkipLast | (CGBitmapInfo)kCGBitmapByteOrder32Big;
            CGContextRef ctx = CGBitmapContextCreate(
                rgbx,
                w,
                h,
                8,
                rgbx_row_bytes,
                cs,
                bitmap_info
            );
            CGColorSpaceRelease(cs);
            if (!ctx) {
                free(rgbx);
                CGImageRelease(cg_img);
                copy_err(err_buf, err_len, @"Failed to create CoreGraphics bitmap context");
                return -3;
            }

            CGRect rect = CGRectMake(0.0, 0.0, (CGFloat)w, (CGFloat)h);
            CGContextSetRGBFillColor(ctx, 0.0, 0.0, 0.0, 1.0);
            CGContextFillRect(ctx, rect);
            CGContextDrawImage(ctx, rect, cg_img);
            CGContextRelease(ctx);
            CGImageRelease(cg_img);

            uint8_t *rgb = (uint8_t *)malloc(rgb_bytes);
            if (!rgb) {
                free(rgbx);
                copy_err(err_buf, err_len, @"Out of memory allocating RGB buffer");
                return -3;
            }
            for (size_t i = 0; i < (size_t)px_count; i++) {
                size_t s = i * 4;
                size_t d = i * 3;
                rgb[d] = rgbx[s];
                rgb[d + 1] = rgbx[s + 1];
                rgb[d + 2] = rgbx[s + 2];
            }
            free(rgbx);

            *out_rgb = rgb;
            *out_w = (uint32_t)w;
            *out_h = (uint32_t)h;
            *out_orientation = orient;
            *out_focal_35mm = f35;
            *out_focal_mm = fmm;
            return 0;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_len, [NSString stringWithFormat:@"Objective-C exception: %@", ex.reason]);
            return -1;
        }
    }
}

void splat_macos_free_buffer(uint8_t *ptr) {
    if (ptr) {
        free(ptr);
    }
}

int splat_macos_encode_test_image(
    const uint8_t *rgb,
    uint32_t w,
    uint32_t h,
    const char *uti_utf8,
    uint8_t **out_bytes,
    size_t *out_len,
    char *err_buf,
    size_t err_len
) {
    @autoreleasepool {
        @try {
            if (!rgb || w == 0 || h == 0 || !uti_utf8 || !out_bytes || !out_len) {
                copy_err(err_buf, err_len, @"Invalid encode arguments");
                return -1;
            }
            *out_bytes = NULL;
            *out_len = 0;

            size_t px = (size_t)w * (size_t)h;
            size_t rgbx_bytes = px * 4;
            uint8_t *rgbx = (uint8_t *)malloc(rgbx_bytes);
            if (!rgbx) {
                copy_err(err_buf, err_len, @"Out of memory");
                return -1;
            }
            for (size_t i = 0; i < px; i++) {
                rgbx[i * 4] = rgb[i * 3];
                rgbx[i * 4 + 1] = rgb[i * 3 + 1];
                rgbx[i * 4 + 2] = rgb[i * 3 + 2];
                rgbx[i * 4 + 3] = 255;
            }

            CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if (!cs) {
                cs = CGColorSpaceCreateDeviceRGB();
            }
            CGBitmapInfo bitmap_info =
                (CGBitmapInfo)kCGImageAlphaNoneSkipLast | (CGBitmapInfo)kCGBitmapByteOrder32Big;
            CGDataProviderRef provider = CGDataProviderCreateWithData(NULL, rgbx, rgbx_bytes, NULL);
            CGImageRef cg_img = CGImageCreate(
                w,
                h,
                8,
                32,
                (size_t)w * 4,
                cs,
                bitmap_info,
                provider,
                NULL,
                false,
                kCGRenderingIntentDefault
            );
            CGDataProviderRelease(provider);
            CGColorSpaceRelease(cs);
            if (!cg_img) {
                free(rgbx);
                copy_err(err_buf, err_len, @"CGImageCreate failed");
                return -1;
            }

            CFStringRef uti = CFStringCreateWithCString(
                kCFAllocatorDefault,
                uti_utf8,
                kCFStringEncodingUTF8
            );
            NSMutableData *dst_data = [NSMutableData data];
            CGImageDestinationRef dst = CGImageDestinationCreateWithData(
                (__bridge CFMutableDataRef)dst_data,
                uti,
                1,
                NULL
            );
            if (uti) {
                CFRelease(uti);
            }
            if (!dst) {
                CGImageRelease(cg_img);
                free(rgbx);
                copy_err(err_buf, err_len, @"CGImageDestinationCreateWithData unsupported");
                return -2;
            }
            CGImageDestinationAddImage(dst, cg_img, NULL);
            bool finalized = CGImageDestinationFinalize(dst);
            CFRelease(dst);
            CGImageRelease(cg_img);
            free(rgbx);

            if (!finalized || dst_data.length == 0) {
                copy_err(err_buf, err_len, @"CGImageDestinationFinalize failed");
                return -1;
            }
            uint8_t *buf = (uint8_t *)malloc(dst_data.length);
            if (!buf) {
                copy_err(err_buf, err_len, @"Out of memory");
                return -1;
            }
            memcpy(buf, dst_data.bytes, dst_data.length);
            *out_bytes = buf;
            *out_len = dst_data.length;
            return 0;
        } @catch (NSException *ex) {
            copy_err(err_buf, err_len, [NSString stringWithFormat:@"Objective-C exception: %@", ex.reason]);
            return -1;
        }
    }
}
