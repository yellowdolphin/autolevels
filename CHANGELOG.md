# Changelog
### v1.6.1
Release date: 2026-12-26
- Prevent ExifTool failure in PyInstaller build on some ubuntu versions

### v1.6.0
Release date: 2026-12-18
- Drop Python 3.10 support (end of life)
- Migrate to python-lcms2 0.4
- Refactor color management
- Apply gamma to exported curves
- Drop --saturation-first, --saturation-before-gamma
- Make infer_gamma more precise

### v1.5.3
Release date: 2026-12-02
- Fix: 'PosixPath' object has no attribute 'translate'

### v1.5.2
Release date: 2026-11-29
- pin python-lcms2 version

### v1.5.1
Release date: 2026-11-19
- smoothen curves with Gaussian convolution

### v1.5.0
Release date: 2026-11-15
- RawTherapee PP3 partial profile export
- ACV export
- Export of Adobe Lightroom-compatible XMP presets
- 1D LUT .cube export
- New --roi (region of interest) option
- Support for RetroShine 1.4

### v1.4.0
Release date: 2026-10-28
- Adds ICC color management (lcms2)
- Fixes some exiftool bugs
- Drop Python 3.9 support
- Support for RetroShine 1.3

### v1.3.6
Release date: 2026-05-09
- Don't write "\_original" files

### v1.3.5
Release date: 2026-05-09
- Preserve EXIF/MakerNote, XMP, IPTC metadata whenever possible
- Embed ICC profile whenever known
- Always append missing file extension

### v1.3.4
Release date: 2025-12-04
- Fix "None < int", handle large whiteclip

### v1.3.3
Release date: 2025-11-18
- Return after failed singe file processing
- Improve callback error messages

### v1.3.2
Release date: 2025-11-17
- Support Python 3.14
- Fix UTF-8 file names on Windows

### v1.3.1
Release date: 2025-10-31
- Avoid onnxruntime bug on win32

### v1.3.0
Release date: 2025-09-23
- New export feature for darktable XMP files
- Preserve EXIF and embedded ICC profiles in TIFF, PNG, WebP

### v1.2.2
Release date: 2025-08-18
- Fix piexif.transfer (skip non-JPEG images)

### v1.2.1
Release date: 2025-07-05
- Fix inference with saturation-first

### v1.2.0
Release date: 2025-05-28
- Add support for ONNX models

### v1.1.4
Release date: 2025-05-09
- Return image as BytesIO

### v1.1.3
Release date: 2025-04-25
- Pass images as BytesIO

### v1.1.2
Release date: 2025-04-17
- Pass argv to RetroShine

### v1.1.1
Release date: 2025-04-17
- Support RetroShine fast preview with loaded_model

### v1.1.0
Release date: 2025-04-16
- 16/48-bit support for PNG, TIFF
- Support ICC-profiles
- Callback and improved support for RetroShine

### v1.0.1
Released date: 2015-04-16
- github workflow
- test against PIL 11

### v1.0.0
Release date: 2024-11-08
- Simplified CLI options
- Python f-string options
- Semantic Versioning
- Tests and pyproject.toml

### v0.2.0
Release date: 2024-09-03
- Support Free Curve Inference models

### v0.1.0
Release date: 2024-01-21
- JPEG: Preserve EXIF and quality
- Add Versioning
- Add Changelog
- Dump version/parameters in comment/EXIF
