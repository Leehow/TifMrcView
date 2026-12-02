/// Reads a text file of the acquisition (an mdoc, tilt angles) without
/// insisting on UTF-8: instrument PCs write them in the local code page or
/// UTF-16, and one odd byte in a comment must not fail a whole folder.
pub fn read(path: impl AsRef<std::path::Path>) -> std::io::Result<String> {
    let b = std::fs::read(path)?;
    let utf16 = |rest: &[u8], le: bool| {
        let u: Vec<u16> = rest.chunks_exact(2).map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect();
        String::from_utf16_lossy(&u)
    };
    Ok(match b.as_slice() {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, true),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, false),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ => String::from_utf8_lossy(&b).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn odd_bytes_and_utf16_do_not_fail() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("a.mdoc");
        std::fs::write(&p, b"[T]\nNote = caf\xe9 \xb5m\nTiltAngle = 3\n").unwrap();
        assert!(super::read(&p).unwrap().contains("TiltAngle = 3"));
        let mut u = vec![0xFF, 0xFE];
        for c in "TiltAngle = 5\n".encode_utf16() { u.extend(c.to_le_bytes()); }
        std::fs::write(&p, u).unwrap();
        assert_eq!(super::read(&p).unwrap(), "TiltAngle = 5\n");
    }
}
