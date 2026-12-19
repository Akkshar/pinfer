//! The GPT-2 byte-to-unicode table.
//!
//! Byte-level BPE vocabularies spell every token with printable characters:
//! the 188 bytes that are already printable (`!`..`~`, `¡`..`¬`, `®`..`ÿ`)
//! stand for themselves, and the other 68 bytes (controls, space, DEL, NBSP,
//! soft hyphen) map to U+0100, U+0101, ... in byte order. So a space is `Ġ`
//! and a newline is `Ċ`.

/// Number of bytes that are not their own printable character.
const N_SHIFTED: usize = 68;

const fn is_printable(b: u8) -> bool {
    matches!(b, 33..=126 | 161..=172 | 174..=255)
}

/// The 68 shifted bytes in ascending order: `SHIFTED[i]` is spelled `U+0100 + i`.
const SHIFTED: [u8; N_SHIFTED] = {
    let mut out = [0u8; N_SHIFTED];
    let mut n = 0;
    let mut b = 0usize;
    while b < 256 {
        if !is_printable(b as u8) {
            out[n] = b as u8;
            n += 1;
        }
        b += 1;
    }
    out
};

/// The character that spells byte `b`.
pub const BYTE_TO_CHAR: [char; 256] = {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    let mut b = 0usize;
    while b < 256 {
        out[b] = if is_printable(b as u8) {
            b as u8 as char
        } else {
            let c = 0x100 + n;
            n += 1;
            match char::from_u32(c) {
                Some(c) => c,
                None => '\0',
            }
        };
        b += 1;
    }
    out
};

/// The byte that character `c` spells, if it is one of the 256 table characters.
pub fn char_to_byte(c: char) -> Option<u8> {
    let c = c as u32;
    if c < 256 {
        let b = c as u8;
        return is_printable(b).then_some(b);
    }
    let i = c.checked_sub(0x100)? as usize;
    SHIFTED.get(i).copied()
}

/// The bytes a vocabulary string spells, or `None` if any character is outside the table.
pub fn spelled_bytes(token: &str) -> Option<Vec<u8>> {
    token.chars().map(char_to_byte).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_a_bijection() {
        let mut seen = std::collections::HashSet::new();
        for b in 0..=255u8 {
            let c = BYTE_TO_CHAR[b as usize];
            assert!(seen.insert(c), "duplicate char for {b}");
            assert_eq!(char_to_byte(c), Some(b));
        }
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn known_spellings() {
        assert_eq!(BYTE_TO_CHAR[b' ' as usize], 'Ġ');
        assert_eq!(BYTE_TO_CHAR[b'\n' as usize], 'Ċ');
        assert_eq!(BYTE_TO_CHAR[b'\t' as usize], 'ĉ');
        assert_eq!(BYTE_TO_CHAR[0], 'Ā');
        assert_eq!(BYTE_TO_CHAR[0x7f], 'ġ');
        assert_eq!(BYTE_TO_CHAR[0xa0], 'ł');
        assert_eq!(BYTE_TO_CHAR[0xad], 'Ń');
        assert_eq!(BYTE_TO_CHAR[b'a' as usize], 'a');
        assert_eq!(BYTE_TO_CHAR[0xff], 'ÿ');
    }

    #[test]
    fn foreign_chars_do_not_map() {
        assert_eq!(char_to_byte('日'), None);
        assert_eq!(char_to_byte('\u{144}'), None); // one past the last shifted char (U+0143)
        assert_eq!(char_to_byte(' '), None);
        assert_eq!(spelled_bytes("Ġthe"), Some(b" the".to_vec()));
        let mut want = b"<|x|>".to_vec();
        want.push(0xe9); // 'é' (U+00E9) spells the single byte 0xE9
        assert_eq!(spelled_bytes("<|x|>é"), Some(want));
    }
}
