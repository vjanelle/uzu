//! Anchor all operations to the locked directory, even if its path changes.
use std::{
    fs::{self, DirBuilder, File, Metadata},
    io,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::Path,
};

use rustix::{
    fs::{AtFlags, CWD, Dir, Mode, OFlags, RenameFlags, fstatvfs, openat, renameat_with, statat, unlinkat},
    process::geteuid,
};

use super::record::Id;

const SAFE: OFlags = OFlags::NOFOLLOW.union(OFlags::CLOEXEC).union(OFlags::NONBLOCK);
const PRIVATE: Mode = Mode::RUSR.union(Mode::WUSR);

fn verify(
    meta: &Metadata,
    directory: bool,
) -> io::Result<()> {
    let ok = if directory {
        meta.is_dir() && meta.mode() & 0o7777 == 0o700
    } else {
        meta.is_file() && meta.nlink() == 1 && meta.mode() & 0o7777 == 0o600
    };
    if !ok || meta.uid() != geteuid().as_raw() {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(())
}

fn name(
    id: Id,
    extension: &str,
) -> String {
    format!("{}.{extension}", blake3::Hash::from_bytes(id).to_hex())
}

pub(super) struct Directory(File);

impl Directory {
    pub fn lock(root: &Path) -> io::Result<Self> {
        let parent = root.parent().ok_or(io::ErrorKind::InvalidInput)?;
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        DirBuilder::new().mode(0o700).recursive(true).create(parent)?;
        let path = fs::canonicalize(parent)?.join(root.file_name().ok_or(io::ErrorKind::InvalidInput)?);
        match DirBuilder::new().mode(0o700).create(&path) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
            result => result?,
        }
        let dir = File::from(openat(CWD, &path, SAFE | OFlags::DIRECTORY, Mode::empty())?);
        verify(&dir.metadata()?, true)?;
        dir.try_lock()?;
        Ok(Self(dir))
    }

    pub fn available(&self) -> io::Result<u64> {
        verify(&self.0.metadata()?, true)?;
        let stat = fstatvfs(&self.0)?;
        stat.f_bavail.checked_mul(stat.f_frsize).ok_or(io::ErrorKind::InvalidData.into())
    }

    fn open(
        &self,
        name: &str,
        create: bool,
    ) -> io::Result<File> {
        verify(&self.0.metadata()?, true)?;
        let flags = if create {
            OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY
        } else {
            OFlags::RDONLY
        };
        let file = File::from(openat(&self.0, name, SAFE | flags, PRIVATE)?);
        verify(&file.metadata()?, false)?;
        Ok(file)
    }

    pub fn records(
        &self,
        max: usize,
    ) -> io::Result<Vec<Id>> {
        let mut ids = Vec::new();
        let mut abandoned = Vec::new();
        for entry in Dir::read_from(&self.0)? {
            let entry = entry?;
            let Ok(filename) = entry.file_name().to_str() else {
                continue;
            };
            let Some((stem, extension)) = filename.split_once('.') else {
                continue;
            };
            let Ok(hash) = blake3::Hash::from_hex(stem) else {
                continue;
            };
            if hash.to_hex().as_str() != stem {
                continue;
            }
            match extension {
                "uzu" if ids.len() >= max => return Err(io::ErrorKind::StorageFull.into()),
                "uzu" => ids.push(*hash.as_bytes()),
                "tmp" if abandoned.len() >= max => return Err(io::ErrorKind::StorageFull.into()),
                "tmp" => abandoned.push(filename.to_owned()),
                _ => (),
            }
        }
        // Do not change the directory during enumeration. A skipped record
        // could cause an existing store to appear new.
        for filename in abandoned {
            self.open(&filename, false)?;
            unlinkat(&self.0, filename, AtFlags::empty())?;
        }
        Ok(ids)
    }

    pub fn read(
        &self,
        id: Id,
    ) -> io::Result<File> {
        self.open(&name(id, "uzu"), false)
    }

    pub fn remove_corrupt(
        &self,
        id: Id,
        file: &File,
    ) -> io::Result<()> {
        let pinned = file.metadata()?;
        let named = self.read(id)?.metadata()?;
        if named.dev() != pinned.dev() || named.ino() != pinned.ino() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        unlinkat(&self.0, name(id, "uzu"), AtFlags::empty())?;
        Ok(())
    }

    pub fn remove(
        &self,
        id: Id,
    ) -> io::Result<()> {
        self.read(id)?;
        unlinkat(&self.0, name(id, "uzu"), AtFlags::empty())?;
        Ok(())
    }

    pub fn temporary<'a>(
        &'a self,
        id: Id,
        cleanup_failed: &'a mut bool,
    ) -> io::Result<Temporary<'a>> {
        let filename = name(id, "tmp");
        let file = self.open(&filename, true)?;
        Ok(Temporary {
            dir: &self.0,
            file,
            filename,
            id,
            cleanup_failed,
        })
    }
}

pub(super) struct Temporary<'a> {
    dir: &'a File,
    pub file: File,
    filename: String,
    id: Id,
    cleanup_failed: &'a mut bool,
}

impl Temporary<'_> {
    fn verify_name(&self) -> io::Result<()> {
        let file = self.file.metadata()?;
        verify(&file, false)?;
        let named = statat(self.dir, &self.filename, AtFlags::SYMLINK_NOFOLLOW)?;
        if named.st_dev as u64 != file.dev() || named.st_ino as u64 != file.ino() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(())
    }

    pub fn commit(mut self) -> io::Result<()> {
        self.file.sync_all()?;
        verify(&self.dir.metadata()?, true)?;
        self.verify_name()?;
        let target = name(self.id, "uzu");
        renameat_with(self.dir, &self.filename, self.dir, &target, RenameFlags::NOREPLACE)?;
        self.filename = target;
        self.verify_name()?;
        self.dir.sync_all()?;
        self.filename.clear();
        Ok(())
    }
}

impl Drop for Temporary<'_> {
    fn drop(&mut self) {
        if !self.filename.is_empty() {
            *self.cleanup_failed =
                self.verify_name().is_err() || unlinkat(self.dir, &self.filename, AtFlags::empty()).is_err();
        }
    }
}
