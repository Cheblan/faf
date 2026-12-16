# stb - vendored single-header image codec

Unmodified copies from the official repository, https://github.com/nothings/stb (checked against master at
`21866938dc82`, 2026-12-11):

- `stb_image.h` - v2.34, the image decoder (PNG, JPEG, GIF, BMP, TGA) used by `serve/vision_preprocess.cpp`.
  sha256 `dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020`
- `stb_image_write.h` - v1.19, an encoder used only by the tests (they write real image bytes and decode them
  back); the server never compiles against it. sha256 `5d89edc8bffd848f3e138b2a1dbec67aadbed591894bde16ade7c83dc233af9b`

Both are public domain (or MIT, at your choice - the license text is at the end of each file). The
`STB_IMAGE_IMPLEMENTATION` / `STB_IMAGE_WRITE_IMPLEMENTATION` definitions live in `third_party/stb_impl/stb_impl.cpp`,
so the implementation is compiled once and the rest of the tree includes only the declarations.
