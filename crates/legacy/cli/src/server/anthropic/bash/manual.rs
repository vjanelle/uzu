//! Extract plain text from system manuals. Never run a formatter, a shell, or the proposed executable.
use flate2::read::GzDecoder;
use std::{fs::File, io::Read, path::Path};

const ROOTS: &[&str] = &[
    "/usr/share/man",
    #[cfg(target_os = "macos")]
    "/Library/Developer/CommandLineTools/usr/share/man",
    #[cfg(target_os = "macos")]
    "/Applications/Xcode.app/Contents/Developer/usr/share/man",
];

pub(super) fn lookup(
    program: &str,
    options: &[String],
) -> Option<String> {
    let path = Path::new(program);
    if program.contains('/') && !matches!(path.parent()?.to_str()?, "/bin" | "/usr/bin" | "/sbin" | "/usr/sbin") {
        return None;
    }
    let name = path.file_name()?.to_str()?;
    for root in ROOTS {
        for section in ["1", "8"] {
            if let Some(page) = read_page(Path::new(root), name, section) {
                let text = excerpt(&page, options);
                return (!text.is_empty()).then(|| format!("{name}: {text}"));
            }
        }
    }
    None
}

fn read_page(
    root: &Path,
    name: &str,
    section: &str,
) -> Option<String> {
    if name.len() > 100 || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._+-".contains(&c)) {
        return None;
    }
    let root = root.canonicalize().ok()?;
    let dir = root.join(format!("man{section}"));
    let mut file = format!("{name}.{section}");
    // Some system pages are aliases, e.g. unlink.1 contains only ".so man1/rm.1".
    for _ in 0..3 {
        let path = dir.join(&file);
        let path = path.canonicalize().or_else(|_| dir.join(format!("{file}.gz")).canonicalize()).ok()?;
        if !path.starts_with(&root) || !path.is_file() {
            return None;
        }
        let input = File::open(&path).ok()?.take(512 * 1024);
        let reader: Box<dyn Read> = if path.extension()? == "gz" {
            Box::new(GzDecoder::new(input))
        } else {
            Box::new(input)
        };
        let mut page = String::new();
        reader.take(512 * 1024).read_to_string(&mut page).ok()?;
        let Some(alias) = page.trim().strip_prefix(".so ") else {
            return Some(page);
        };
        let target = alias.strip_prefix(&format!("man{section}/"))?;
        if target.contains('/') || !target.ends_with(&format!(".{section}")) {
            return None;
        }
        file = target.to_owned();
    }
    None
}

// Read common mdoc, man and Git-generated headings. Unsupported markup is omitted.
fn plain(line: &str) -> String {
    let text = if let Some(mac) = line.strip_prefix('.') {
        let Some((kind, text)) = mac.split_once(' ') else {
            return String::new();
        };
        match kind {
            "Fl" => return format!("-{text}"),
            "Ar" | "Cm" | "Ic" | "B" | "I" | "BR" | "BI" | "IR" | "RB" | "Li" | "Em" | "Sx" | "Dq" => text,
            _ => return String::new(),
        }
    } else {
        line
    };
    text.replace("\\-", "-")
        .replace("\\&", "")
        .replace("\\(cq", "'")
        .replace("\\fB", "")
        .replace("\\fI", "")
        .replace("\\fR", "")
        .replace("\\fP", "")
        .replace('"', "")
}

fn excerpt(
    page: &str,
    options: &[String],
) -> String {
    let mut lines = page.lines().peekable();
    let mut result = String::new();
    let mut matched = Vec::new();
    while let Some(line) = lines.next() {
        if let Some(desc) = line.strip_prefix(".Nd ") {
            result = desc.chars().take(140).collect();
        } else if matches!(line, ".SH NAME" | ".SH \"NAME\"")
            && let Some(desc) = lines.find(|s| !s.starts_with('.') && !s.trim().is_empty())
        {
            result = plain(desc).chars().take(140).collect();
        }
        if options.is_empty() && !result.is_empty() {
            break;
        }
        let header = match line {
            ".TP" | ".PP" => plain(lines.next().unwrap_or_default()),
            _ if line.starts_with(".It Fl ") => line[7..]
                .split(" , ")
                .map(|item| {
                    let key = item.trim_start_matches("Fl ").split_whitespace().next().unwrap_or_default();
                    format!("-{key}")
                })
                .collect::<Vec<_>>()
                .join(" "),
            _ if line.starts_with(".It Ic ") => line[7..].to_owned(),
            _ => continue,
        };
        let Some(key) = header.split([' ', ',', '=', '\t']).find(|key| options.iter().any(|opt| opt == key)) else {
            continue;
        };
        if matched.iter().any(|previous| previous == key) {
            continue;
        }
        let mut body = String::new();
        while let Some(next) = lines.peek() {
            if [".It ", ".TP", ".PP", ".RE", ".SH ", ".Sh ", ".El"].iter().any(|s| next.starts_with(s)) {
                break;
            }
            let part = plain(lines.next().unwrap());
            if part.is_empty() {
                continue;
            }
            if !body.is_empty() {
                body.push(' ');
            }
            body.push_str(part.trim());
            if body.ends_with('.') || body.len() >= 220 {
                break;
            }
        }
        if !body.is_empty() {
            result.push_str(&format!(" [{key}] "));
            let body = body.replace(" .", ".").replace(" ,", ",");
            let prefix = &body[..body.floor_char_boundary(220)];
            if prefix.len() == body.len() {
                result.push_str(prefix);
            } else if let Some(end) = prefix.rfind(". ") {
                result.push_str(&prefix[..=end]);
            } else {
                result.push_str(prefix.rsplit_once(' ').map_or(prefix, |(words, _)| words));
                result.push('…');
            }
            matched.push(key.to_owned());
            if matched.len() == 5 {
                break;
            }
        }
    }
    result
}

#[cfg(test)]
#[path = "../../../../unit/server/manual_test.rs"]
mod tests;
