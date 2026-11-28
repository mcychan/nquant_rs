use palette::{IntoColor, Lab, Srgb};

pub struct CielabConvertor;

impl CielabConvertor {
	pub const XYZ_WHITE_REFERENCE_Y: f64 = 100.0;

	// Bridge Lab type mapping cleanly to palette's Lab structure
	pub fn rgb_to_lab(c1: &ril::Rgba) -> Lab {
		let srgb = Srgb::new(
			c1.r as f32 / 255.0,
			c1.g as f32 / 255.0,
			c1.b as f32 / 255.0,
		);
		srgb.into_color()
	}

	pub fn lab_to_rgb(lab: Lab, alpha: u8) -> ril::Rgba {
		let srgb: Srgb = lab.into_color();
		ril::Rgba::new(
			(srgb.red.clamp(0.0, 1.0) * 255.0).round() as u8,
			(srgb.green.clamp(0.0, 1.0) * 255.0).round() as u8,
			(srgb.blue.clamp(0.0, 1.0) * 255.0).round() as u8,
			alpha,
		)
	}

	fn deg_to_rad(deg: f64) -> f64 {
		deg * (std::f64::consts::PI / 180.0)
	}

	pub fn l_prime_div_k_l_s_l(lab1: Lab, lab2: Lab) -> f64 {
		let k_l = 1.0f64;
		let delta_l_prime = lab2.l - lab1.l;
		let bar_l_prime = (lab1.l + lab2.l) / 2.0;
		let s_l = 1.0 + ((0.015 * (bar_l_prime - 50.0).powi(2)) / (20.0 + (bar_l_prime - 50.0).powi(2)).sqrt());
		delta_l_prime as f64 / (k_l * s_l as f64)
	}

	pub fn c_prime_div_k_l_s_l(
		lab1: Lab,
		lab2: Lab,
		a1_prime: &mut f64,
		a2_prime: &mut f64,
		c_prime1: &mut f64,
		c_prime2: &mut f64,
	) -> f64 {
		let k_c = 1.0f64;
		let pow25_to_7 = 6103515625.0f32;
		let c1 = (lab1.a.powi(2) + lab1.b.powi(2)).sqrt();
		let c2 = (lab2.a.powi(2) + lab2.b.powi(2)).sqrt();
		let bar_c = (c1 + c2) / 2.0;
		let g = 0.5 * (1.0 - (bar_c.powf(7.0) / (bar_c.powf(7.0) + pow25_to_7)).sqrt()) as f64;
		
		*a1_prime = (1.0 + g) * lab1.a as f64;
		*a2_prime = (1.0 + g) * lab2.a as f64;

		*c_prime1 = (*a1_prime * *a1_prime + lab1.b as f64 * lab1.b as f64).sqrt();
		*c_prime2 = (*a2_prime * *a2_prime + lab2.b as f64 * lab2.b as f64).sqrt();
		let delta_c_prime = *c_prime2 - *c_prime1;
		let bar_c_prime = (*c_prime1 + *c_prime2) / 2.0;

		let s_c = 1.0 + (0.045 * bar_c_prime);
		delta_c_prime / (k_c * s_c)
	}

	pub fn h_prime_div_k_l_s_l(
		lab1: Lab,
		lab2: Lab,
		a1_prime: f64,
		a2_prime: f64,
		c_prime1: f64,
		c_prime2: f64,
		bar_c_prime: &mut f64,
		bar_h_prime: &mut f64,
	) -> f64 {
		let k_h = 1.0f64;
		let deg360_in_rad = Self::deg_to_rad(360.0);
		let deg180_in_rad = Self::deg_to_rad(180.0);
		let c_prime_product = c_prime1 * c_prime2;

		let h_prime1 = if lab1.b == 0.0 && a1_prime == 0.0 {
			0.0
		} else {
			let h = (lab1.b as f64).atan2(a1_prime);
			if h < 0.0 { h + deg360_in_rad } else { h }
		};

		let h_prime2 = if lab2.b == 0.0 && a2_prime == 0.0 {
			0.0
		} else {
			let h = (lab2.b as f64).atan2(a2_prime);
			if h < 0.0 { h + deg360_in_rad } else { h }
		};

		let delta_h_prime = if c_prime_product == 0.0 {
			0.0
		} else {
			let mut dh = h_prime2 - h_prime1;
			if dh < -deg180_in_rad {
				dh += deg360_in_rad;
			} else if dh > deg180_in_rad {
				dh -= deg360_in_rad;
			}
			dh
		};

		let delta_h = 2.0 * c_prime_product.sqrt() * (delta_h_prime / 2.0).sin();
		let h_prime_sum = h_prime1 + h_prime2;

		if c_prime_product == 0.0 {
			*bar_h_prime = h_prime_sum;
		} else {
			if (h_prime1 - h_prime2).abs() <= deg180_in_rad {
				*bar_h_prime = h_prime_sum / 2.0;
			} else if h_prime_sum < deg360_in_rad {
				*bar_h_prime = (h_prime_sum + deg360_in_rad) / 2.0;
			} else {
				*bar_h_prime = (h_prime_sum - deg360_in_rad) / 2.0;
			}
		}

		*bar_c_prime = (c_prime1 + c_prime2) / 2.0;
		let t = 1.0 - (0.17 * (*bar_h_prime - Self::deg_to_rad(30.0)).cos())
			+ (0.24 * (2.0 * *bar_h_prime).cos())
			+ (0.32 * (3.0 * *bar_h_prime + Self::deg_to_rad(6.0)).cos())
			- (0.20 * (4.0 * *bar_h_prime - Self::deg_to_rad(63.0)).cos());
		
		let s_h = 1.0 + (0.015 * *bar_c_prime * t);
		delta_h / (k_h * s_h)
	}

	pub fn r_t(bar_c_prime: f64, bar_h_prime: f64, c_term: f64, h_term: f64) -> f64 {
		let pow25_to_7 = 6103515625.0f64;
		let delta_theta = Self::deg_to_rad(30.0) * (-((bar_h_prime - Self::deg_to_rad(275.0)) / Self::deg_to_rad(25.0)).powi(2)).exp();
		let r_c = 2.0 * (bar_c_prime.powf(7.0) / (bar_c_prime.powf(7.0) + pow25_to_7)).sqrt();
		let r_t = -((2.0 * delta_theta).sin()) * r_c;
		r_t * c_term * h_term
	}

	pub fn ciede2000(lab1: Lab, lab2: Lab) -> f64 {
		let l_term = Self::l_prime_div_k_l_s_l(lab1, lab2);
		let mut a1_prime = 0.0;
		let mut a2_prime = 0.0;
		let mut c1_prime = 0.0;
		let mut c2_prime = 0.0;
		let c_term = Self::c_prime_div_k_l_s_l(lab1, lab2, &mut a1_prime, &mut a2_prime, &mut c1_prime, &mut c2_prime);
		let mut bar_c_prime = 0.0;
		let mut bar_h_prime = 0.0;
		let h_term = Self::h_prime_div_k_l_s_l(lab1, lab2, a1_prime, a2_prime, c1_prime, c2_prime, &mut bar_c_prime, &mut bar_h_prime);
		let rt = Self::r_t(bar_c_prime, bar_h_prime, c_term, h_term);

		l_term.powi(2) + c_term.powi(2) + h_term.powi(2) + rt
	}

	fn gamma_to_linear(channel: u8) -> f64 {
		let c = channel as f64 / 255.0;
		if c < 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
	}

	pub fn y_diff(c1: &ril::Rgba, c2: &ril::Rgba) -> f64 {
		let color_2_y = |c: &ril::Rgba| {
			let sr = Self::gamma_to_linear(c.r);
			let sg = Self::gamma_to_linear(c.g);
			let sb = Self::gamma_to_linear(c.b);
			sr * 0.2126 + sg * 0.7152 + sb * 0.0722
		};
		let y1 = color_2_y(c1);
		let y2 = color_2_y(c2);
		(y2 - y1).abs() * Self::XYZ_WHITE_REFERENCE_Y
	}

	pub fn u_diff(c1: &ril::Rgba, c2: &ril::Rgba) -> f64 {
		let color_2_u = |c: &ril::Rgba| -0.09991 * c.r as f64 - 0.33609 * c.g as f64 + 0.436 * c.b as f64;
		(color_2_u(c2) - color_2_u(c1)).abs()
	}
}