use reqwest::Url;
use serde_json::Value;

pub(super) const EXPLANATION: &str = "Direct GitHub fetch refused. Use the GitHub CLI (gh) instead. Use gh api for files or API data, gh repo clone for a repository, or gh release download for release assets.";

// Match the entire literal command. No extra flags, expansions, file redirects
// or shell commands qualify for advisory risk scoring.
pub(super) fn masked_status(command: &str) -> bool {
    let command = command.trim_matches([' ', '\t']);
    let command = command.strip_prefix("which gh && ").unwrap_or(command);
    let Some(rest) = command.strip_prefix("gh auth status") else {
        return false;
    };
    let rest = rest.strip_prefix(" 2>&1").unwrap_or(rest);
    rest.is_empty()
        || rest.strip_prefix(" | head -").is_some_and(|n| {
            let n = n.strip_prefix("n ").unwrap_or(n);
            !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
        })
}

fn github_url(value: &str) -> bool {
    let value = value.trim();
    let url = if value.contains("://") {
        Url::parse(value)
    } else {
        Url::parse(&format!("https://{}", value.strip_prefix("//").unwrap_or(value)))
    };
    let Ok(url) = url else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    ["github.com", "githubusercontent.com"]
        .iter()
        .any(|domain| host == *domain || host.strip_suffix(domain).is_some_and(|prefix| prefix.ends_with('.')))
}

pub(super) fn web_fetch(call: &Value) -> bool {
    matches!(call["name"].as_str(), Some("WebFetch" | "web_fetch" | "fetch"))
        && call["input"]["url"].as_str().is_some_and(github_url)
}

// Inspect the arguments of the actual command. A URL in a comment, a file
// body or an argument to gh is not a separate download.
pub(super) fn download(
    program: &str,
    args: &[&str],
) -> bool {
    let git = matches!(program, "git-clone" | "git-fetch" | "git-pull" | "git-ls-remote");
    if !git && !matches!(program, "curl" | "wget" | "wget2" | "aria2c" | "http" | "https" | "fetch") {
        return false;
    }
    args.iter().any(|arg| {
        let arg = arg.strip_prefix("--url=").unwrap_or(arg);
        (git && arg.starts_with("git@github.com:")) || (!arg.starts_with('-') && github_url(arg))
    })
}
