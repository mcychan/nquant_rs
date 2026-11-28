fn main() {
	if std::env::var("CARGO_CFG_WINDOWS").is_ok() {
		let mut res = winres::WindowsResource::new();
		res.set("FileVersion", "1.3.8.0")
			.set("ProductVersion", "1.3.8.0")
			.set("CompanyName", "Miller Cy Chan")
			.set("FileDescription", "nquant_rs includes top 6 color quantization algorithms producing high quality optimized images.")
			.set("InternalName", "nquant_rs.exe")
			.set("LegalCopyright", "Copyright © 2019 - 2026")
			.set("OriginalFilename", "nquant_rs.exe")
			.set("ProductName", "nquant_rs")
			.compile()
			.unwrap();
	}
}
