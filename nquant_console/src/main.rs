use nquant_main::apng_writer::ApngWriter;
use nquant_main::bitmap_utilities;
use nquant_main::dbl_gng_quantizer::DblGNGQuantizer;
use nquant_main::dw_pnn_khm_lab_quantizer::DwPnnKhmLabQuantizer;
use nquant_main::otsu::Otsu;
use nquant_main::pnn_lab_quantizer::PnnLabQuantizer;
use nquant_main::pnn_quantizer::PnnQuantizer;
use nquant_main::ga::ap_nsga_iii::ApNsgaIII;
use nquant_main::pnn_lab_ga_quantizer::PnnLabGaQuantizer;
use nquant_main::trait_rs::Quantizer;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Config {
    max_colors: u32,
    dither: bool,
    target_dir: PathBuf,
    algorithm: String,
    source_path: PathBuf,
    fps: i32,
}

impl Config {
    fn get_workspace_root() -> String {
        let mut current_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

        while current_dir.parent().is_some() {
            if current_dir.join("Cargo.toml").exists() && current_dir.join("nquant-console").exists() {
                return current_dir.to_string_lossy().into_owned();
            }
            current_dir = current_dir.parent().unwrap().to_path_buf();
        }

        ".".to_string()
    }

    fn parse_args() -> Self {
        let args: Vec<String> = env::args().collect();

        let mut max_colors = 256u32;
        let mut dither = true;
        let mut target_dir = PathBuf::new();
        let mut algorithm = "PNNLAB".to_string();
        let mut fps = -1i32;

        #[cfg(debug_assertions)]
        let mut source_path = PathBuf::from(format!("{}/samples/SE5x9.jpg", Self::get_workspace_root()));

        #[cfg(not(debug_assertions))]
        let mut source_path: PathBuf;

        if args.len() > 1 {
            #[cfg(not(debug_assertions))]
            {
                source_path = PathBuf::from(&args[1]);
            }
            #[cfg(debug_assertions)]
            {
                if !args[1].starts_with('-') && !args[1].starts_with('/') {
                    source_path = PathBuf::from(&args[1]);
                }
            }

            let mut i = 1;
            if !source_path.as_os_str().is_empty() && args.len() > 2 {
                i = 2;
            } else if source_path.as_os_str().is_empty() {
                source_path = PathBuf::from(&args[1]);
                i = 2;
            }

            while i < args.len() {
                let arg = args[i].to_uppercase();
                if arg.starts_with('-') || arg.starts_with('/') || arg.starts_with('–') {
                    if i + 1 >= args.len() {
                        Self::print_usage();
                        std::process::exit(1);
                    }
                    let val = &args[i + 1];
                    let flag = &arg[1..];

                    match flag {
                        "M" => {
                            if let Ok(m) = val.parse::<u32>() {
                                max_colors = m.clamp(2, 65536);
                            } else {
                                Self::print_usage();
                                std::process::exit(1);
                            }
                        }
                        "D" => {
                            let d_upper = val.to_uppercase();
                            if d_upper == "Y" {
                                dither = true;
                            } else if d_upper == "N" {
                                dither = false;
                            } else {
                                Self::print_usage();
                                std::process::exit(1);
                            }
                        }
                        "O" => {
                            target_dir = PathBuf::from(val);
                        }
                        "A" => {
                            algorithm = val.to_uppercase();
                            if algorithm != "OTSU"
                                && algorithm != "PNNLAB+"
                                && !algorithm.starts_with("PNN")
                                && algorithm != "DBLGNG"
                                && algorithm != "DWPNNK"
                            {
                                Self::print_usage();
                                std::process::exit(1);
                            }
                            if algorithm == "OTSU" {
                                max_colors = 2;
                            }
                        }
                        "F" => {
                            if let Ok(f) = val.parse::<i32>() {
                                fps = f.min(30);
                            } else {
                                Self::print_usage();
                                std::process::exit(1);
                            }
                        }
                        _ => {
                            Self::print_usage();
                            std::process::exit(1);
                        }
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else {
            #[cfg(not(debug_assertions))]
            {
                Self::print_usage();
                std::process::exit(1);
            }
        }

        Config {
            max_colors,
            dither,
            target_dir,
            algorithm,
            source_path,
            fps,
        }
    }

    fn print_usage() {
        println!();
        println!("usage: nquant <input image path> [options]");
        println!();
        println!("Valid options:");
        println!("  /m : Max Colors (pixel-depth) - Maximum number of colors for the output format to support. The default is 256 (8-bit).");
        println!("  /d : Dithering or not? y or n.");
        println!("  /a : Algorithm used - Choose from [pnn, pnnlab, pnnlab+, dblgng, dwpnnk, otsu].");
        println!("  /o : Output image file dir. The default is <source image path directory>");
        println!("  /f : Frame per second.");
    }
}

fn current_dir_or_dot() -> PathBuf {
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_target_dir_for_file(source_path: &Path, target_dir: &Path) -> PathBuf {
    if !target_dir.as_os_str().is_empty() && target_dir.exists() {
        if target_dir.is_dir() {
            fs::canonicalize(target_dir).unwrap_or_else(|_| target_dir.to_path_buf())
        } else {
            target_dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
                .unwrap_or_else(current_dir_or_dot)
        }
    } else {
        source_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
            .unwrap_or_else(current_dir_or_dot)
    }
}

fn resolve_target_dir_for_batch(target_dir: &Path) -> PathBuf {
    if !target_dir.as_os_str().is_empty() && target_dir.exists() {
        fs::canonicalize(target_dir).unwrap_or_else(|_| target_dir.to_path_buf())
    } else {
        current_dir_or_dot()
    }
}

fn build_output_file_path(source_path: &Path, algorithm: &str, max_colors: u32, resolved_target_dir: &Path) -> PathBuf {
    let stem = source_path.file_stem().unwrap_or_default().to_string_lossy();
    resolved_target_dir.join(format!("{}-{}quant{}.png", stem, algorithm, max_colors))
}

fn print_converted_path(label: &str, target_path: &Path) {
    let display_path = fs::canonicalize(target_path).unwrap_or_else(|_| target_path.to_path_buf());
    let path_str = display_path.to_string_lossy();
    let clean_path = path_str.strip_prefix(r"\\?\").unwrap_or(&path_str);
    println!("{} {}", label, clean_path);
}

fn handle_processed_image(processed: bitmap_utilities::ProcessedImage, target_path: &Path) {
    match processed {
        bitmap_utilities::ProcessedImage::Image(img) => {
            if let Err(e) = img.save(ril::ImageFormat::Png, target_path) {
                println!("Failed to save image: {}", e);
            } else {
                print_converted_path("Converted image:", target_path);
            }
        }
        bitmap_utilities::ProcessedImage::Bytes(bytes) => {
            if let Err(e) = fs::write(target_path, &bytes) {
                println!("Failed to save image: {}", e);
            } else {
                print_converted_path("Converted image:", target_path);
            }
        }
    }
}

fn do_process_single(source_path: &Path, algorithm: &str, max_colors: u32, dither: bool, target_dir: &Path) {
    if !source_path.exists() {
        println!("The source file {} you specified does not exist.", source_path.display());
        return;
    }

    let resolved_target_dir = resolve_target_dir_for_file(source_path, target_dir);
    let dest_path = build_output_file_path(source_path, algorithm, max_colors, &resolved_target_dir);

    let start_time = Instant::now();

    let img = match ril::Image::<ril::Rgba>::open(source_path) {
        Ok(image) => image,
        Err(e) => {
            println!("Failed to open image: {}", e);
            return;
        }
    };

    match algorithm {
        "OTSU" => {
            let mut otsu = Otsu::new();
            println!("nQuant Color Quantizer: {}", otsu);

            let bytes = if let bitmap_utilities::ProcessedImage::Bytes(b) =
                otsu.convert_gray_scale_to_binary(&img, false, dither)
            {
                b
            } else {
                panic!("Expected ProcessedImage::Bytes");
            };

            if let Err(e) = fs::write(&dest_path, &bytes) {
                println!("Failed to save image: {}", e);
            } else {
                print_converted_path("Converted black and white image:", &dest_path);
            }
        }
        "PNNLAB+" => {
            if max_colors < 3 {
                let mut quantizer = PnnLabQuantizer::new();
                println!("nQuant Color Quantizer: {}", quantizer);
                let mut n_max_colors = max_colors;
                let processed = quantizer.quantize_image(&img, &mut n_max_colors, 0, dither);
                handle_processed_image(processed, &dest_path);
            } else {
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
                println!("\n{}", best.get_result_string());

                let mut bytes_list = best.quantize_image(1, dither);
                if let Some(bytes) = bytes_list.pop() {
                    handle_processed_image(bitmap_utilities::ProcessedImage::Bytes(bytes), &dest_path);
                }
            }
        }
        other => {
            let mut quantizer: Box<dyn Quantizer> = match other {
                "DBLGNG" => Box::new(DblGNGQuantizer::new()),
                "DWPNNK" => Box::new(DwPnnKhmLabQuantizer::new()),
                s if s.starts_with("PNNLAB") => Box::new(PnnLabQuantizer::new()),
                _ => Box::new(PnnQuantizer::new()),
            };

            println!("nQuant Color Quantizer: {}", quantizer);
            let mut n_max_colors = max_colors;
            let processed = quantizer.quantize_image(&img, &mut n_max_colors, 0, dither);
            handle_processed_image(processed, &dest_path);
        }
    }

    println!("Completed in {:.3?} secs.", start_time.elapsed().as_secs_f64());
}

fn quantize_frames_with_ga_palette(
    frames: &[ril::Image<ril::Rgba>],
    max_colors: u32,
    dither: bool,
) -> Option<Vec<Vec<u8>>> {
    if frames.is_empty() {
        return None;
    }

    let bitmap_widths = Vec::with_capacity(frames.len());

    let pq = PnnLabQuantizer::new();
    let pq_ga = PnnLabGaQuantizer::new(
        pq,
        frames,
        bitmap_widths,
        max_colors,
    );

    let mut alg = ApNsgaIII::new(pq_ga, 2, 2, 80.0, 3.0);
    alg.run(9999, -f32::EPSILON);

    let mut best = alg.result();
    println!("\n{}", best.get_result_string());

    // Encode every frame against the same global palette so indices match frame 0
    let png_list = best.quantize_image(frames.len() as u32, dither);
    Some(png_list)
}

fn process_directory(source_dir: &Path, algorithm: &str, max_colors: u32, dither: bool, fps: i32, target_dir: &Path) {
    if !target_dir.as_os_str().is_empty() && !target_dir.exists() {
        if let Err(e) = fs::create_dir_all(target_dir) {
            println!("Failed to create target directory {}: {}", target_dir.display(), e);
            return;
        }
    }

    let resolved_target_dir = resolve_target_dir_for_batch(target_dir);

    let paths = match fs::read_dir(source_dir) {
        Ok(entries) => {
            let mut p: Vec<PathBuf> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .collect();
            p.sort();
            p
        }
        Err(_) => {
            println!("Could not read directory: {}", source_dir.to_string_lossy().into_owned());
            return;
        }
    };

    let start_time = Instant::now();

    if fps < 0 {
        for path in paths {
            if path.is_file() {
                do_process_single(&path, algorithm, max_colors, dither, &resolved_target_dir);
            }
        }
    } else {
        let mut frames: Vec<ril::Image<ril::Rgba>> = Vec::new();
        let mut first_stem: Option<String> = None;

        for path in paths {
            if path.is_file() {
                if first_stem.is_none() {
                    first_stem = Some(path.file_stem().unwrap_or_default().to_string_lossy().into_owned());
                }
                if let Ok(img) = ril::Image::<ril::Rgba>::open(&path) {
                    frames.push(img);
                }
            }
        }

        let png_list = quantize_frames_with_ga_palette(&frames, max_colors, dither)
            .unwrap_or_default();

        if !png_list.is_empty() {
            let stem = first_stem.unwrap_or_else(|| "output".to_string());
            let apng_path = resolved_target_dir.join(format!("{}-{}quant{}.png", stem, algorithm, max_colors));
            let mut writer = ApngWriter::new(fps, true);
            if writer.add_images(&png_list) {
                if let Err(e) = writer.save(&apng_path.to_string_lossy()) {
                    println!("Failed to save APNG: {}", e);
                } else {
                    print_converted_path("Converted image:", &apng_path);
                }
            } else {
                println!("Failed to assemble APNG frames.");
            }
        }
    }

    println!("Completed in {:.3?} secs.", start_time.elapsed().as_secs_f64());
}

fn main() {
    let config = Config::parse_args();

    if config.source_path.is_dir() {
        process_directory(
            &config.source_path,
            &config.algorithm,
            config.max_colors,
            config.dither,
            config.fps,
            &config.target_dir,
        );
    } else {
        do_process_single(
            &config.source_path,
            &config.algorithm,
            config.max_colors,
            config.dither,
            &config.target_dir,
        );
    }
}