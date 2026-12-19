//! Matching of special tokens (`<|im_start|>` and friends) in raw text.

/// A byte trie over the special-token strings. A lookup walks as far as the
/// text agrees with some token and reports the longest complete one, so
/// scanning left to right gives leftmost-longest matches (the HF
/// `added_tokens` behaviour).
#[derive(Default)]
pub(crate) struct SpecialTrie {
    nodes: Vec<Node>,
    n_tokens: usize,
}

#[derive(Default)]
struct Node {
    /// Sorted by byte, so lookup is a binary search.
    children: Vec<(u8, u32)>,
    token: Option<u32>,
}

impl SpecialTrie {
    pub(crate) fn new() -> SpecialTrie {
        SpecialTrie {
            nodes: vec![Node::default()],
            n_tokens: 0,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.n_tokens == 0
    }

    /// Add `text` as token `id`. Empty strings are ignored (they would match
    /// everywhere). If the same string is added twice the first id is kept.
    pub(crate) fn insert(&mut self, text: &[u8], id: u32) {
        if text.is_empty() {
            return;
        }
        let mut at = 0usize;
        for &b in text {
            let found = self.nodes[at]
                .children
                .binary_search_by_key(&b, |&(c, _)| c);
            at = match found {
                Ok(i) => self.nodes[at].children[i].1 as usize,
                Err(i) => {
                    let new = self.nodes.len();
                    self.nodes.push(Node::default());
                    self.nodes[at].children.insert(i, (b, new as u32));
                    new
                }
            };
        }
        if self.nodes[at].token.is_none() {
            self.nodes[at].token = Some(id);
            self.n_tokens += 1;
        }
    }

    /// The longest special token that is a prefix of `text`: `(byte length, id)`.
    pub(crate) fn longest_prefix(&self, text: &[u8]) -> Option<(usize, u32)> {
        let mut at = 0usize;
        let mut best = None;
        for (i, &b) in text.iter().enumerate() {
            let node = &self.nodes[at];
            let Ok(k) = node.children.binary_search_by_key(&b, |&(c, _)| c) else {
                break;
            };
            at = node.children[k].1 as usize;
            if let Some(id) = self.nodes[at].token {
                best = Some((i + 1, id));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_wins() {
        let mut t = SpecialTrie::new();
        t.insert(b"<|a|>", 1);
        t.insert(b"<|a|><|b|>", 2);
        t.insert(b"<", 3);
        assert_eq!(t.longest_prefix(b"<|a|><|b|>x"), Some((10, 2)));
        assert_eq!(t.longest_prefix(b"<|a|>x"), Some((5, 1)));
        assert_eq!(t.longest_prefix(b"<|a|"), Some((1, 3)));
        assert_eq!(t.longest_prefix(b"x<"), None);
        assert_eq!(t.longest_prefix(b""), None);
    }

    #[test]
    fn empty_and_duplicate_strings() {
        let mut t = SpecialTrie::new();
        assert!(t.is_empty());
        t.insert(b"", 9);
        assert!(t.is_empty());
        t.insert(b"ab", 1);
        t.insert(b"ab", 2);
        assert_eq!(t.longest_prefix(b"abc"), Some((2, 1)));
    }
}
