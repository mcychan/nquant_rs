# nquant_rs Color Quantizer
Fast pairwise nearest neighbor-based algorithm with a high-performance Rust core and console application.

`nquant_rs` is a modern Rust color quantizer producing high-quality PNG8, PNG4, PNG1 images using algorithms optimized for maximum visual fidelity. 

### Why Rust?
* **Lightning Speed:** Delivers execution performance comparable to C++ while maintaining absolute memory safety.
* **Fearless Concurrency:** Leverages `rayon` for data-parallel optimization during density-weighted K-harmonic means refinement and genetic algorithms.
* **Cross-Platform & Unicode Safe:** Robust path handling via `PathBuf` ensures seamless, native UTF-8 and UTF-16 file path support across Windows and Linux.
* **Library & CLI Integration:** Easily integrate it directly into your own Rust applications or use the provided multi-platform command-line binary.

Less artifacts are produced by using advanced dithering techniques such as the Generalized Hilbert ("gilbert") space-filling curve and partial Blue noise distribution to diffuse minimized quantization errors.

---

## Library Usage Examples
### 1. Image Quantization via the Quantizer Trait
If you are using nquant-main as a library in your Rust project, you can quantize images using any quantizer implementing Quantizer (such as PnnQuantizer, PnnLabQuantizer, or DwPnnKhmLabQuantizer) and handle the resulting ProcessedImage:

```rust
use nquant_main::bitmap_utilities::ProcessedImage;
use nquant_main::dbl_gng_quantizer::DblGNGQuantizer;
use nquant_main::dw_pnn_khm_lab_quantizer::DwPnnKhmLabQuantizer;
use nquant_main::pnn_lab_quantizer::PnnLabQuantizer;
use nquant_main::pnn_quantizer::PnnQuantizer;
use nquant_main::trait_rs::Quantizer;
use ril::prelude::*;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut max_colors: u32 = 256;
    let dither = true;
    let algorithm = "PNNLAB";

    let mut quantizer: Box<dyn Quantizer> = match algorithm {
        "DBLGNG" => Box::new(DblGNGQuantizer::new()),
        "DWPNNK" => Box::new(DwPnnKhmLabQuantizer::new()),
        s if s.starts_with("PNNLAB") => Box::new(PnnLabQuantizer::new()),
        _ => Box::new(PnnQuantizer::new()),
    };

    let img = Image::<Rgba>::open("samples/SE5x9.jpg")?;
    let processed = quantizer.quantize_image(&img, &mut max_colors, 0, dither);

    match processed {
        ProcessedImage::Image(out_img) => {
            out_img.save(ImageFormat::Png, "output-quant.png")?;
        }
        ProcessedImage::Bytes(bytes) => {
            fs::write("output-quant.png", &bytes)?;
        }
    }

    println!("Converted image successfully.");
    Ok(())
}
```

### 2. Single-Image Optimization with PNNLAB+ (PnnLabGaQuantizer + ApNsgaIII), returning a `ProcessedImage::Bytes` PNG buffer:

```rust
use nquant_main::ga::ap_nsga_iii::ApNsgaIII;
use nquant_main::pnn_lab_ga_quantizer::PnnLabGaQuantizer;
use nquant_main::pnn_lab_quantizer::PnnLabQuantizer;
use ril::prelude::*;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let max_colors: u32 = 256;
    let dither = true;
    let img = Image::<Rgba>::open("samples/SE5x9.jpg")?;

    let pq = PnnLabQuantizer::new();
    let pq_ga = PnnLabGaQuantizer::new(
        pq,
        std::slice::from_ref(&img),
        Vec::with_capacity(1),
        max_colors,
    );

    let mut alg = ApNsgaIII::new(pq_ga, 2, 2, 80.0, 3.0);
    alg.run(9999, -f32::EPSILON);

    let mut best = alg.result();
    let mut bytes_list = best.quantize_image(1, dither);
    if let Some(bytes) = bytes_list.pop() {
        fs::write("output-pnnlab-plus.png", &bytes)?;
        println!("Converted image successfully.");
    }

    Ok(())
}
```

### 3. Otsu's Image Segmentation (Binarization)
The Otsu method performs global adaptive binarization by maximizing inter-class variance, returning a `ProcessedImage::Bytes` PNG buffer:

```rust
use nquant_main::bitmap_utilities::ProcessedImage;
use nquant_main::otsu::Otsu;
use ril::prelude::*;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dither = true;
    let mut otsu = Otsu::new();
    let img = Image::<Rgba>::open("samples/SE5x9.jpg")?;

    let ProcessedImage::Bytes(bytes) = otsu.convert_gray_scale_to_binary(&img, false, dither) else {
        return Err("Expected ProcessedImage::Bytes from Otsu binarization".into());
    };

    fs::write("output-otsu.png", &bytes)?;
    println!("Converted black and white image successfully.");
    Ok(())
}
```

### 4. Shared Palette Quantization & APNG Assembly
To quantize multiple frames against a shared palette via `PnnLabGaQuantizer` and `ApNsgaIII` and write them out as an APNG with `ApngWriter`:

```rust
use nquant_main::apng_writer::ApngWriter;
use nquant_main::ga::ap_nsga_iii::ApNsgaIII;
use nquant_main::pnn_lab_ga_quantizer::PnnLabGaQuantizer;
use nquant_main::pnn_lab_quantizer::PnnLabQuantizer;
use ril::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frames = vec![
        Image::<Rgba>::open("frames/frame_001.png")?,
        Image::<Rgba>::open("frames/frame_002.png")?,
    ];
    let max_colors: u32 = 256;
    let dither = true;
    let fps: i32 = 15;

    let pq = PnnLabQuantizer::new();
    let pq_ga = PnnLabGaQuantizer::new(pq, &frames, Vec::with_capacity(frames.len()), max_colors);

    let mut alg = ApNsgaIII::new(pq_ga, 2, 2, 80.0, 3.0);
    alg.run(9999, -f32::EPSILON);

    let mut best = alg.result();
    let png_list = best.quantize_image(frames.len() as u32, dither);

    let mut writer = ApngWriter::new(fps, true);
    if writer.add_images(&png_list) {
        writer.save("output-animation.png")?;
        println!("Saved APNG successfully.");
    }

    Ok(())
}
```

If you are using the command line. Assuming you are in the same directory as nquant_rs.exe, you would enter: nquant_rs yourImage.jpg /o yourNewImage.png

To switch algorithms, /a otsu can perform the above black and white conversion.

nquant_rs will quantize yourImage.jpg and create yourNewImage.png in the same directory.

There are a few configuration arguments you can optionaly use to try and influence how the image gets quantized. These are explained in the console application.