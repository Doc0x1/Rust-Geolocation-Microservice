use reverse_geocoder::{Locations, ReverseGeocoder};

/// Wraps `Locations` + `ReverseGeocoder` so both live in the same owned struct.
/// `ReverseGeocoder<'a>` borrows from `Locations`, so they must be co-owned.
pub struct Geocoder {
    // SAFETY: `geocoder` holds a reference into `locations`.
    // We ensure `locations` is never moved after construction
    // by boxing it and never exposing a mutable reference.
    _locations: Box<Locations>,
    geocoder: ReverseGeocoder<'static>,
}

impl Geocoder {
    pub fn new() -> Self {
        let locations = Box::new(Locations::from_memory());
        // SAFETY: `locations` is heap-allocated (Box) and will not move for
        // the lifetime of this struct. We extend the lifetime to `'static`
        // to satisfy the borrow — this is safe as long as `Geocoder` owns
        // `locations` and we do not expose `&mut Locations`.
        let geocoder = unsafe {
            let loc_ref: &'static Locations =
                &*(&*locations as *const Locations);
            ReverseGeocoder::new(loc_ref)
        };
        Self { _locations: locations, geocoder }
    }

    pub fn search(&self, lat: f32, lon: f32) -> String {
        match self.geocoder.search((lat as f64, lon as f64)) {
            Some(res) => format!(
                "{}, {}, {}",
                res.record.name, res.record.admin1, res.record.cc
            ),
            None => "Unknown location".to_string(),
        }
    }
}

// SAFETY: `Geocoder` owns all data it references. No aliased mutable access.
unsafe impl Send for Geocoder {}
unsafe impl Sync for Geocoder {}
