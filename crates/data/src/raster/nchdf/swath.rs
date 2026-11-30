//! HDF-EOS5 swaths: a field under `/HDFEOS/SWATHS/<swath>/` is placed by its swath's
//! `Geolocation Fields/Latitude` and `Longitude`, either one-dimensional (a track of profiles,
//! as MLS and MOPITT write) or two-dimensional (a scan of along-track × cross-track pixels, as
//! OMI writes), and resampled onto a regular latitude/longitude grid.
//!
//! A scan's pixels fill the ground between their centres: each pair of triangles between four
//! neighbouring centres is filled cell by cell with the value of the nearest centre, and the
//! scan's edge reaches half a pixel past its outer centres, as a mesh plot draws it. A track's
//! samples are drawn as dots, as a scatter plot draws them. Triangles that span far more than
//! the swath's spacing (a gap in the orbit) or a quarter of the globe in longitude (near a pole)
//! are left empty; the grid wraps across the antimeridian when it spans the globe.

use hdf5_reader::{Dataset, Hdf5File, SliceInfo, SliceInfoElem};

use super::{MAX_BANDS, attr_f64, attr_string, fail, read_f64, valid_range};
use crate::Result;
use crate::raster::{ColorHint, Crs, GeoTransform, Raster, max_samples};

/// The most cells (of all bands together) a resampled swath takes.
const MAX_CELLS: usize = 32 * 1024 * 1024;
/// A dot's radius, in degrees, for a track's sample (about a scatter plot's dot on a world map).
const DOT_DEGREES: f64 = 0.4;

/// A swath's geolocation, as a field's dimensions use it.
struct Geolocation {
    lat: Vec<f64>,
    lon: Vec<f64>,
    /// Along-track samples, and cross-track pixels (1 for a track).
    rows: usize,
    cols: usize,
    /// The field's dimensions that are the geolocation's (along, then cross when a scan).
    axes: Vec<usize>,
}

/// The swath a field path is in (`/HDFEOS/SWATHS/<swath>/…`), when it is in one.
pub(super) fn swath_name(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("/HDFEOS/SWATHS/")?;
    rest.split_once('/').map(|(s, _)| s)
}

/// Whether a one-dimensional variable is a track's field: numeric, in a swath's `Data Fields`
/// or `Geolocation Fields`, and as long as its swath's one-dimensional latitude (its dimension
/// scales and other lists, such as MOPITT's `nPrs` or `PressureGrid`, aren't).
pub(super) fn is_track_field(f: &Hdf5File, path: &str, ds: &Dataset) -> bool {
    let Some(swath) = swath_name(path) else { return false };
    let in_fields = path.contains("/Data Fields/") || path.contains("/Geolocation Fields/");
    if !(in_fields && ds.ndim() == 1 && ds.shape()[0] > 1 && super::numeric(ds.dtype())) {
        return false;
    }
    let lat = f.dataset(&format!("/HDFEOS/SWATHS/{swath}/Geolocation Fields/Latitude"));
    lat.is_ok_and(|l| l.shape() == ds.shape())
}

fn geolocation(f: &Hdf5File, swath: &str, dims: &[u64]) -> Option<std::result::Result<Geolocation, String>> {
    let base = format!("/HDFEOS/SWATHS/{swath}/Geolocation Fields/");
    let open = |names: &[&str]| names.iter().find_map(|n| f.dataset(&format!("{base}{n}")).ok());
    let lat = open(&["Latitude", "latitude", "Lat", "lat"])?;
    let lon = open(&["Longitude", "longitude", "Lon", "lon"])?;
    Some(read_geolocation(&lat, &lon, dims))
}

fn read_geolocation(lat: &Dataset, lon: &Dataset, dims: &[u64]) -> std::result::Result<Geolocation, String> {
    let g = lat.shape().to_vec();
    if g != lon.shape() || !(1..=2).contains(&g.len()) {
        return Err("its swath's latitude and longitude don't share one shape of one or two dimensions, so it is shown unplaced".into());
    }
    // The field's dimensions holding the geolocation's, in order (its leading ones, as a rule).
    let mut axes = Vec::new();
    let mut from = 0;
    for len in &g {
        match (from..dims.len()).find(|k| dims[*k] == *len) {
            Some(k) => {
                axes.push(k);
                from = k + 1;
            }
            None => break,
        }
    }
    if axes.len() != g.len() {
        let shape = |d: &[u64]| d.iter().map(u64::to_string).collect::<Vec<_>>().join(" × ");
        return Err(format!("its shape ({}) doesn't hold its swath's geolocation ({}), so it is shown unplaced", shape(dims), shape(&g)));
    }
    let all = SliceInfo::all(g.len());
    let lat = read_f64(lat, &all)?;
    let lon = read_f64(lon, &all)?;
    let (rows, cols) = (g[0] as usize, g.get(1).map_or(1, |c| *c as usize));
    Ok(Geolocation { lat, lon, rows, cols, axes })
}

/// A swath field resampled onto a latitude/longitude grid: `None` when `path` isn't in a swath
/// or its swath gives no latitude/longitude (it is then read as before), an error message when
/// they don't fit it.
pub(super) fn read(f: &Hdf5File, stem: &str, path: &str, ds: &Dataset, lost: &mut Vec<String>) -> Option<Result<Raster>> {
    let swath = swath_name(path)?;
    let dims = ds.shape().to_vec();
    let geo = match geolocation(f, swath, &dims)? {
        Ok(g) => g,
        Err(why) => {
            lost.push(why);
            return None;
        }
    };
    Some(read_field(stem, path, ds, &dims, &geo, std::mem::take(lost)))
}

fn read_field(stem: &str, path: &str, ds: &Dataset, dims: &[u64], geo: &Geolocation, mut lost: Vec<String>) -> Result<Raster> {
    let n = dims.len();
    let others: Vec<usize> = (0..n).filter(|k| !geo.axes.contains(k)).collect();
    let band_axis = others.first().copied();
    let band_count = band_axis.map_or(1, |a| dims[a].clamp(1, MAX_BANDS));
    if let Some(a) = band_axis.filter(|a| dims[*a] > MAX_BANDS) {
        lost.push(format!("{} of its {} layers along its dimension {} are shown", MAX_BANDS, dims[a], a + 1));
    }
    if others.iter().skip(1).any(|k| dims[*k] > 1) {
        lost.push("only the first step of its further dimensions is shown".to_string());
    }
    let values = Values::of(ds);
    let all = SliceInfoElem::Slice { start: 0, end: u64::MAX, step: 1 };
    let mut samples = Vec::with_capacity(band_count as usize);
    for b in 0..band_count {
        let sel: Vec<SliceInfoElem> = (0..n)
            .map(|k| match k {
                _ if geo.axes.contains(&k) => all.clone(),
                _ if Some(k) == band_axis => SliceInfoElem::Index(b),
                _ => SliceInfoElem::Index(0),
            })
            .collect();
        let raw = read_f64(ds, &SliceInfo { selections: sel }).map_err(|e| fail(path, e))?;
        samples.push(raw.into_iter().map(|x| values.get(x)).collect::<Vec<f32>>());
    }
    let grid = resample(geo, &samples).ok_or_else(|| fail(path, "its swath has no valid latitude/longitude"))?;
    lost.push(format!(
        "its swath is resampled onto a {:.3}° latitude/longitude grid from its {} geolocation",
        grid.transform.pixel_width,
        if geo.cols > 1 { "two-dimensional" } else { "one-dimensional" }
    ));
    let name = format!("{stem} {}", path.trim_start_matches('/'));
    let data_type = if values.scaled { "Float32" } else { super::type_name(ds.dtype()) };
    let mut r = Raster::new(name, grid.width, grid.height, grid.bands, grid.transform, Crs::LonLat, None, ColorHint::Gray, data_type)?;
    if band_axis.is_some() {
        for (i, band) in r.bands.iter_mut().enumerate() {
            band.name = format!("{} {}", path.rsplit('/').next().unwrap_or("band"), i);
        }
    }
    if let Some(units) = attr_string(ds, "units").or_else(|| attr_string(ds, "Units")).filter(|u| !u.trim().is_empty()) {
        r.lost.push(format!("values are in {units}"));
    }
    r.lost.extend(lost);
    r.source = Some(path.to_string());
    Ok(r)
}

/// How a swath field's stored numbers become values: CF's `_FillValue`, `missing_value`,
/// `scale_factor` and `add_offset`, or HDF-EOS's `MissingValue`, `ScaleFactor` and `Offset`
/// (OMI: value = ScaleFactor × (stored − Offset)), and the valid range in stored numbers.
struct Values {
    fills: Vec<f64>,
    scale: f64,
    offset: f64,
    /// HDF-EOS's form: the offset is taken off before scaling.
    eos: bool,
    scaled: bool,
    vmin: Option<f64>,
    vmax: Option<f64>,
}

impl Values {
    fn of(ds: &Dataset) -> Self {
        let fills = ["_FillValue", "missing_value", "MissingValue"].iter().filter_map(|a| attr_f64(ds, a)).collect();
        let (vmin, vmax) = valid_range(ds);
        let cf = (attr_f64(ds, "scale_factor"), attr_f64(ds, "add_offset"));
        let eos = (attr_f64(ds, "ScaleFactor"), attr_f64(ds, "Offset"));
        let (scale, offset, is_eos) = if cf.0.is_some() || cf.1.is_some() {
            (cf.0.unwrap_or(1.0), cf.1.unwrap_or(0.0), false)
        } else {
            (eos.0.unwrap_or(1.0), eos.1.unwrap_or(0.0), true)
        };
        let scaled = scale != 1.0 || offset != 0.0;
        Self { fills, scale, offset, eos: is_eos, scaled, vmin, vmax }
    }

    fn get(&self, x: f64) -> f32 {
        // A fill stored as `f32` matches whether compared as `f64` or as `f32`.
        let fill = self.fills.iter().any(|f| x == *f || (x as f32) == (*f as f32));
        if fill || !x.is_finite() || self.vmin.is_some_and(|m| x < m) || self.vmax.is_some_and(|m| x > m) {
            return f32::NAN;
        }
        (if self.eos { self.scale * (x - self.offset) } else { x * self.scale + self.offset }) as f32
    }
}

/// A swath resampled onto a grid.
struct Grid {
    transform: GeoTransform,
    width: u32,
    height: u32,
    bands: Vec<Vec<f32>>,
}

/// A longitude in [-180, 180).
fn wrap_lon(lon: f64) -> f64 {
    (lon + 180.0).rem_euclid(360.0) - 180.0
}

/// A latitude/longitude that places a sample (fill values such as -999 or -1e30 don't).
fn valid(lat: f64, lon: f64) -> bool {
    lat.is_finite() && lon.is_finite() && lat.abs() <= 90.0 && lon.abs() <= 360.0
}

/// The angle in degrees between two nearby points, as seen from the Earth's centre (near enough
/// for spacing).
fn spacing(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dlat = b.0 - a.0;
    let dlon = wrap_lon(b.1 - a.1) * ((a.0 + b.0) / 2.0).to_radians().cos();
    dlat.hypot(dlon)
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.retain(|x| x.is_finite() && *x > 0.0);
    if v.is_empty() {
        return None;
    }
    let mid = v.len() / 2;
    Some(*v.select_nth_unstable_by(mid, f64::total_cmp).1)
}

fn resample(geo: &Geolocation, bands: &[Vec<f32>]) -> Option<Grid> {
    let (rows, cols) = (geo.rows, geo.cols);
    let at = |i: usize, j: usize| (geo.lat[i * cols + j], wrap_lon(geo.lon[i * cols + j]));
    let ok = |i: usize, j: usize| valid(geo.lat[i * cols + j], geo.lon[i * cols + j]);
    // The swath's spacing along its track (and across it, for a scan), the median of neighbours'.
    let mid_col = cols / 2;
    let along =
        median((1..rows).filter(|i| ok(*i - 1, mid_col) && ok(*i, mid_col)).map(|i| spacing(at(i - 1, mid_col), at(i, mid_col))).collect());
    let across = if cols > 1 {
        let mid_row = rows / 2;
        median((1..cols).filter(|j| ok(mid_row, *j - 1) && ok(mid_row, *j)).map(|j| spacing(at(mid_row, j - 1), at(mid_row, j))).collect())
    } else {
        None
    };
    let scan = cols > 1;
    // A scan's cells are its smallest spacing; a track's half its spacing, at most a quarter degree.
    let mut cell = match (along, across) {
        (Some(a), Some(c)) => a.min(c),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => 0.25,
    };
    if !scan {
        cell = (cell / 2.0).min(0.25);
    }
    cell = cell.max(0.01);
    let pad = if scan { cell * 2.0 } else { DOT_DEGREES };
    // The extent of its valid samples (a scan's reaches a half pixel past its edge).
    let (mut south, mut north, mut west, mut east) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (la, lo) in geo.lat.iter().zip(&geo.lon) {
        if valid(*la, *lo) {
            let lo = wrap_lon(*lo);
            (south, north, west, east) = (south.min(*la), north.max(*la), west.min(lo), east.max(lo));
        }
    }
    if south > north {
        return None;
    }
    let reach = pad + along.unwrap_or(0.0).max(across.unwrap_or(0.0));
    south = (south - reach).max(-90.0);
    north = (north + reach).min(90.0);
    west = (west - reach).max(-180.0);
    east = (east + reach).min(180.0);
    // Snapped to whole cells from the globe's corner, so neighbouring swaths line up.
    let budget = MAX_CELLS.min(max_samples()) / bands.len().max(1);
    loop {
        let cells = ((east - west) / cell).ceil() * ((north - south) / cell).ceil();
        if cells <= budget as f64 {
            break;
        }
        cell *= (cells / budget as f64).sqrt() * 1.01;
    }
    west = -180.0 + ((west + 180.0) / cell).floor() * cell;
    north = 90.0 - ((90.0 - north) / cell).floor() * cell;
    let width = (((east - west) / cell).ceil() as usize).max(1);
    let height = (((north - south) / cell).ceil() as usize).max(1);
    let wraps = width as f64 * cell >= 359.999;
    let mut out = vec![vec![f32::NAN; width * height]; bands.len()];
    let put = |x: i64, y: i64, k: usize, out: &mut Vec<Vec<f32>>| {
        if y < 0 || y >= height as i64 {
            return;
        }
        let x = if wraps { x.rem_euclid(width as i64) } else { x };
        if x < 0 || x >= width as i64 {
            return;
        }
        let at = y as usize * width + x as usize;
        for (o, b) in out.iter_mut().zip(bands) {
            if !b[k].is_nan() {
                o[at] = b[k];
            }
        }
    };
    let px = |lon: f64| (lon - west) / cell;
    let py = |lat: f64| (north - lat) / cell;
    if scan {
        scan_cells(geo, along.unwrap_or(cell).max(across.unwrap_or(cell)), &px, &py, &mut |x, y, k| put(x, y, k, &mut out));
    } else {
        // A dot per sample, later samples over earlier ones.
        let r = DOT_DEGREES.max(cell * 0.75) / cell;
        let ri = r.ceil() as i64;
        for k in 0..rows {
            if !ok(k, 0) || bands.iter().all(|b| b[k].is_nan()) {
                continue;
            }
            let (la, lo) = at(k, 0);
            let (cx, cy) = (px(lo), py(la));
            let (x0, y0) = (cx.floor() as i64, cy.floor() as i64);
            for dy in -ri..=ri {
                for dx in -ri..=ri {
                    let (x, y) = (x0 + dx, y0 + dy);
                    let (ex, ey) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                    if ex * ex + ey * ey <= r * r {
                        put(x, y, k, &mut out);
                    }
                }
            }
        }
    }
    let transform = GeoTransform { origin_x: west, origin_y: north, pixel_width: cell, pixel_height: -cell };
    Some(Grid { transform, width: width as u32, height: height as u32, bands: out })
}

/// Fills the cells of a scan's pixels: between each four neighbouring pixel centres (two
/// triangles), every cell takes the nearest centre's sample, `put(x, y, sample)`. The scan is
/// first given a ring of centres extrapolated a pixel beyond its edge, holding no sample, so its
/// edge pixels reach halfway to them.
fn scan_cells(geo: &Geolocation, step: f64, px: &dyn Fn(f64) -> f64, py: &dyn Fn(f64) -> f64, put: &mut dyn FnMut(i64, i64, usize)) {
    let (rows, cols) = (geo.rows, geo.cols);
    let (er, ec) = (rows + 2, cols + 2);
    // Extended centres: (lat, unwrapped lon, sample index or none).
    let mut ext: Vec<Option<(f64, f64, Option<usize>)>> = vec![None; er * ec];
    let get = |i: usize, j: usize| {
        let k = i * cols + j;
        valid(geo.lat[k], geo.lon[k]).then(|| (geo.lat[k], geo.lon[k]))
    };
    for i in 0..rows {
        for j in 0..cols {
            ext[(i + 1) * ec + j + 1] = get(i, j).map(|(la, lo)| (la, lo, Some(i * cols + j)));
        }
    }
    // Each ring centre mirrors its inner neighbour across the edge centre beside it.
    let mirror = |edge: Option<(f64, f64, Option<usize>)>, inner: Option<(f64, f64, Option<usize>)>| match (edge, inner) {
        (Some((la, lo, _)), Some((la2, lo2, _))) => {
            let lat = (2.0 * la - la2).clamp(-90.0, 90.0);
            Some((lat, lo + wrap_lon(lo - lo2), None))
        }
        _ => None,
    };
    for i in 1..=rows {
        ext[i * ec] = mirror(ext[i * ec + 1], ext[i * ec + 2.min(cols)]);
        ext[i * ec + ec - 1] = mirror(ext[i * ec + cols], ext[i * ec + cols.saturating_sub(1).max(1)]);
    }
    for j in 0..ec {
        ext[j] = mirror(ext[ec + j], ext[2.min(rows) * ec + j]);
        ext[(er - 1) * ec + j] = mirror(ext[rows * ec + j], ext[rows.saturating_sub(1).max(1) * ec + j]);
    }
    // A triangle whose edge is far longer than the swath's spacing bridges a gap: left empty.
    let longest = step * 8.0;
    for i in 0..er - 1 {
        for j in 0..ec - 1 {
            let q = [ext[i * ec + j], ext[i * ec + j + 1], ext[(i + 1) * ec + j + 1], ext[(i + 1) * ec + j]];
            let Some(q) = q.iter().copied().collect::<Option<Vec<_>>>() else { continue };
            if q.iter().all(|v| v.2.is_none()) {
                continue;
            }
            for tri in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                triangle(tri, longest, px, py, put);
            }
        }
    }
}

fn triangle(
    t: [(f64, f64, Option<usize>); 3],
    longest: f64,
    px: &dyn Fn(f64) -> f64,
    py: &dyn Fn(f64) -> f64,
    put: &mut dyn FnMut(i64, i64, usize),
) {
    // Longitudes unwrapped to the first vertex's, then the whole shifted into [-180, 180).
    let lon0 = wrap_lon(t[0].1);
    let lons = [lon0, lon0 + wrap_lon(t[1].1 - t[0].1), lon0 + wrap_lon(t[2].1 - t[0].1)];
    let (lmin, lmax) = (lons.iter().copied().fold(f64::MAX, f64::min), lons.iter().copied().fold(f64::MIN, f64::max));
    if lmax - lmin > 90.0 {
        return;
    }
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        if spacing((t[a].0, lons[a]), (t[b].0, lons[b])) > longest {
            return;
        }
    }
    let p: Vec<(f64, f64)> = (0..3).map(|k| (px(lons[k]), py(t[k].0))).collect();
    let det = (p[1].1 - p[2].1) * (p[0].0 - p[2].0) + (p[2].0 - p[1].0) * (p[0].1 - p[2].1);
    if det.abs() < 1e-12 {
        return;
    }
    let x0 = p.iter().map(|v| v.0).fold(f64::MAX, f64::min).floor() as i64;
    let x1 = p.iter().map(|v| v.0).fold(f64::MIN, f64::max).ceil() as i64;
    let y0 = p.iter().map(|v| v.1).fold(f64::MAX, f64::min).floor() as i64;
    let y1 = p.iter().map(|v| v.1).fold(f64::MIN, f64::max).ceil() as i64;
    const EPS: f64 = -1e-9;
    for y in y0..y1 {
        for x in x0..x1 {
            let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
            let w0 = ((p[1].1 - p[2].1) * (cx - p[2].0) + (p[2].0 - p[1].0) * (cy - p[2].1)) / det;
            let w1 = ((p[2].1 - p[0].1) * (cx - p[2].0) + (p[0].0 - p[2].0) * (cy - p[2].1)) / det;
            let w2 = 1.0 - w0 - w1;
            if w0 < EPS || w1 < EPS || w2 < EPS {
                continue;
            }
            let nearest = if w0 >= w1 && w0 >= w2 {
                0
            } else if w1 >= w2 {
                1
            } else {
                2
            };
            if let Some(k) = t[nearest].2 {
                put(x, y, k);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(rows: usize, cols: usize, lat0: f64, lon0: f64, d: f64) -> Geolocation {
        let mut lat = Vec::new();
        let mut lon = Vec::new();
        for i in 0..rows {
            for j in 0..cols {
                lat.push(lat0 + i as f64 * d);
                lon.push(wrap_lon(lon0 + j as f64 * d));
            }
        }
        Geolocation { lat, lon, rows, cols, axes: vec![0, 1] }
    }

    /// A scan's pixels land where their centres are, each filling its own cell or so.
    #[test]
    fn a_scan_lands_on_its_centres() {
        let geo = scan(4, 3, 10.0, 20.0, 1.0);
        let band: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let g = resample(&geo, &[band]).unwrap();
        let t = g.transform;
        // Cross-track spacing shrinks with the cosine of the latitude: about 0.98° here.
        assert!(t.pixel_width > 0.95 && t.pixel_width <= 1.0, "{}", t.pixel_width);
        let value = |lat: f64, lon: f64| {
            let x = ((lon - t.origin_x) / t.pixel_width).floor() as usize;
            let y = ((lat - t.origin_y) / t.pixel_height).floor() as usize;
            g.bands[0][y * g.width as usize + x]
        };
        // Centre (row 2, col 1) at 12°N 21°E holds sample 7; a half pixel past the edge, nothing.
        assert_eq!(value(12.1, 21.1), 7.0);
        assert_eq!(value(10.2, 20.2), 0.0);
        assert!(value(8.2, 20.2).is_nan());
    }

    /// A scan across the antimeridian wraps instead of smearing over the globe.
    #[test]
    fn a_scan_across_the_antimeridian() {
        let geo = scan(3, 4, 0.0, 178.5, 1.0);
        let g = resample(&geo, &[vec![1.0; 12]]).unwrap();
        let filled = g.bands[0].iter().filter(|v| !v.is_nan()).count();
        assert!(filled > 0 && filled < 40, "{filled} cells filled");
    }

    /// A track's samples are dots; fill values place nothing.
    #[test]
    fn a_track_of_dots() {
        let geo = Geolocation { lat: vec![0.0, 1.0, -999.0], lon: vec![0.0, 1.0, -999.0], rows: 3, cols: 1, axes: vec![0] };
        let g = resample(&geo, &[vec![5.0, 6.0, 7.0]]).unwrap();
        assert!(g.bands[0].iter().any(|v| *v == 5.0) && g.bands[0].iter().any(|v| *v == 6.0));
        assert!(!g.bands[0].contains(&7.0));
        assert!(g.transform.origin_y <= 3.0 + 1e-9, "the fill latitude doesn't widen the grid");
    }
}
