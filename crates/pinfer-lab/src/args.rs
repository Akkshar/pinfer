//! A tiny argument parser shared by the bins and tools (no clap: keeps the
//! dependency tree small). `--flag value`, `--flag=value`, bare `--switch`,
//! positionals, and everything after `--` kept verbatim.

use std::collections::BTreeMap;

#[derive(Debug, Default)]
pub struct Args {
    pub pos: Vec<String>,
    opts: BTreeMap<String, String>,
    switches: Vec<String>,
    pub rest: Vec<String>,
}

impl Args {
    /// `valued` lists the flags that take a value.
    pub fn parse(argv: impl IntoIterator<Item = String>, valued: &[&str]) -> Result<Args, String> {
        let mut a = Args::default();
        let mut it = argv.into_iter();
        while let Some(x) = it.next() {
            if x == "--" {
                a.rest.extend(it.by_ref());
                break;
            }
            if let Some(name) = x.strip_prefix("--") {
                if let Some((k, v)) = name.split_once('=') {
                    a.opts.insert(k.to_string(), v.to_string());
                } else if valued.contains(&name) {
                    let v = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
                    a.opts.insert(name.to_string(), v);
                } else {
                    a.switches.push(name.to_string());
                }
            } else {
                a.pos.push(x);
            }
        }
        Ok(a)
    }

    pub fn get(&self, k: &str) -> Option<&str> {
        self.opts.get(k).map(String::as_str)
    }

    pub fn has(&self, k: &str) -> bool {
        self.switches.iter().any(|s| s == k)
    }

    pub fn num<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, String> {
        self.get(k)
            .map(|v| {
                v.parse::<T>()
                    .map_err(|_| format!("--{k}: bad number {v:?}"))
            })
            .transpose()
    }

    /// Flags given that are not in `known` (typo guard).
    pub fn unknown(&self, known: &[&str]) -> Option<String> {
        self.opts
            .keys()
            .chain(self.switches.iter())
            .find(|k| !known.contains(&k.as_str()))
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses() {
        let v = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let a = Args::parse(v("run spec.toml --out x --n=3 --dry -- cmd -a"), &["out"]).unwrap();
        assert_eq!(a.pos, ["run", "spec.toml"]);
        assert_eq!(a.get("out"), Some("x"));
        assert_eq!(a.num::<u32>("n").unwrap(), Some(3));
        assert!(a.has("dry"));
        assert_eq!(a.rest, ["cmd", "-a"]);
        assert_eq!(a.unknown(&["out", "n"]), Some("dry".into()));
        assert!(Args::parse(v("--out"), &["out"]).is_err());
    }
}
