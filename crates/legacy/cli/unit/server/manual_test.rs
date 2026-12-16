use super::*;

#[test]
fn unfamiliar_program_gets_only_matching_documentation() {
    let source = ".Sh NAME\n.Nm example\n.Nd copy records\n.Sh DESCRIPTION\n.It Fl a , -all\nCopy everything.\n.It Fl -prune\nDelete records in\n.Ar destination\nabsent from the source.\n.It Fl n\nPreview only.\n";
    let info = excerpt(source, &super::super::option_keys("example", &["-an", "--prune", "private-name"]));
    for expected in ["copy records", "Copy everything", "Delete records in destination", "Preview only"] {
        assert!(info.contains(expected), "{info}");
    }
    let info = excerpt(source, &super::super::option_keys("example", &["-a", "--", "--prune"]));
    assert!(!info.contains("Delete records") && !info.contains("Preview only"));
    let source = ".SH NAME\nwidget \\- manage records\n.SH OPTIONS\n.TP\n.BR \\-r , \" \\-\\-replace\"\nReplace matching records.\n.TP\n.B \\-x\nOther behavior.";
    let info = excerpt(source, &super::super::option_keys("example", &["--replace"]));
    assert!(info.contains("manage records") && info.contains("Replace matching records"), "{info}");
    assert!(!info.contains("Other behavior"));
}

#[test]
fn local_manual_lookup_restricts_names_aliases_and_size() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let section = root.join("man1");
    std::fs::create_dir(&section).unwrap();
    std::fs::write(section.join("example.1"), ".so man1/other.1\n").unwrap();
    std::fs::write(section.join("other.1"), ".Nd delete records\n").unwrap();
    assert!(read_page(root, "example", "1").unwrap().contains("delete records"));
    std::fs::write(section.join("other.1"), ".so man1/example.1\n").unwrap();
    assert!(read_page(root, "example", "1").is_none());
    std::fs::write(section.join("other.1"), ".so ../../outside\n").unwrap();
    assert!(read_page(root, "other", "1").is_none());
    assert!(read_page(root, "../example", "1").is_none());
    assert!(lookup("./example", &[]).is_none());
    assert!(lookup("/project/bin/rm", &[]).is_none());
}

#[test]
fn compressed_manual_and_duplicate_headings_use_one_bounded_hint() {
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("man1")).unwrap();
    let file = File::create(root.path().join("man1/widget.1.gz")).unwrap();
    let mut encoder = GzEncoder::new(file, Compression::default());
    let text = format!(
        ".Nd copy records\n.It Fl x\nRemove unused records. {}\n.It Fl x\nDuplicate fragment.",
        "more ".repeat(100)
    );
    encoder.write_all(text.as_bytes()).unwrap();
    encoder.finish().unwrap();
    let page = read_page(root.path(), "widget", "1").unwrap();
    assert_eq!(excerpt(&page, &["-x".into()]), "copy records [-x] Remove unused records.");
}
