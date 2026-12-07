pub mod bsc;
pub mod recall;
pub mod render;
pub mod sanitize;
pub mod scan;
pub mod scope;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Expose the Rust library as a Python module. Add functions here as needed.
    m.add("__version__", "1.0.0")?;
    Ok(())
}
