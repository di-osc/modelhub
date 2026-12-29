//! A selected set of files from exactly one immutable repository revision.
//! Mutable names are resolved once per cache and pinned only after success.

use super::{
    Backend, BackendManifest, Manifest, RepoKind, RepoManifest, huggingface_client,
    huggingface_manifest, link_artifact, materialize, modelscope_manifest, publish_record,
    read_repo_manifest, snapshot_root,
};
use anyhow::{Context, Result, ensure};
use futures_util::{StreamExt, TryStreamExt};
use globset::{Glob, GlobSet, GlobSetBuilder};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::{Path, PathBuf},
};

/// Options for [`snapshot`] and [`cached_snapshot`]. Only the specified hub is queried.
#[derive(Clone, Debug)]
pub struct SnapshotOptions {
    pub repo_id: String,
    pub backend: Backend,
    pub kind: RepoKind,
    /// A commit, tag or branch. Defaults to the hub's default branch.
    pub revision: Option<String>,
    /// Repository-relative globs. Each must match before exclusions. Empty selects all files.
    pub include: Vec<String>,
    /// Exclusions win over inclusions.
    pub exclude: Vec<String>,
    pub cache_root: PathBuf,
    pub jobs: usize,
    pub progress: bool,
}

impl SnapshotOptions {
    /// Select a model. Set `kind` to [`RepoKind::Dataset`] for a dataset.
    #[must_use]
    pub fn new(repo_id: impl Into<String>, backend: Backend) -> Self {
        Self {
            repo_id: repo_id.into(),
            backend,
            kind: RepoKind::Model,
            revision: None,
            include: Vec::new(),
            exclude: Vec::new(),
            cache_root: crate::cache::cache_dir(),
            jobs: 4,
            progress: false,
        }
    }

    #[must_use]
    pub fn revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = Some(revision.into());
        self
    }

    #[must_use]
    pub fn include(mut self, patterns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.include.extend(patterns.into_iter().map(Into::into));
        self
    }

    #[must_use]
    pub fn exclude(mut self, patterns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.exclude.extend(patterns.into_iter().map(Into::into));
        self
    }
}

/// Local, commit-addressed files. The directory can contain additional files
/// from previous selections of the same commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub path: PathBuf,
    pub revision: String,
    /// Sorted repository-relative paths matched by this request.
    pub files: Vec<String>,
}

/// Check the exact selection without network access, locks or filesystem writes.
/// Returns `None` when the pin, inventory or any selected file is missing.
pub fn cached_snapshot(options: &SnapshotOptions) -> Result<Option<Snapshot>> {
    Request::new(options)?.cached()
}

/// Return the cached selection or fetch missing resources. The first successful
/// request pins its branch or tag in this cache. To choose a new version, pass
/// the desired commit explicitly. Does not link partial trees into native caches.
///
/// ```no_run
/// use modelhub::{Backend, SnapshotOptions, snapshot, cached_snapshot};
/// # async fn run() -> anyhow::Result<()> {
/// let options = SnapshotOptions::new("org/model", Backend::HuggingFace)
///     .include(["config.json", "*.safetensors"]).exclude(["experiments/**"]);
/// let local = snapshot(&options).await?;
/// assert_eq!(cached_snapshot(&options)?, Some(local));
/// # Ok(()) }
/// ```
pub async fn snapshot(options: &SnapshotOptions) -> Result<Snapshot> {
    ensure!(options.jobs > 0, "download concurrency must be at least 1");
    let request = Request::new(options)?;
    if let Some(hit) = request.cached()? {
        return Ok(hit);
    }
    // Never block a runtime thread behind a writer awaiting network I/O.
    let dir = request.repo.clone();
    let _lock = tokio::task::spawn_blocking(move || -> Result<File> {
        fs::create_dir_all(&dir)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join(".modelhub-snapshot.lock"))?;
        lock.lock()?;
        Ok(lock)
    })
    .await??;
    if let Some(hit) = request.cached()? {
        return Ok(hit);
    }
    request.fetch().await
}

struct Request<'a> {
    options: &'a SnapshotOptions,
    repo: PathBuf,
    name: &'a str,
    include: GlobSet,
    exclude: GlobSet,
}

fn globs(patterns: &[String]) -> Result<GlobSet> {
    let mut set = GlobSetBuilder::new();
    for pattern in patterns {
        set.add(Glob::new(pattern).with_context(|| format!("invalid glob `{pattern}`"))?);
    }
    Ok(set.build()?)
}

fn valid_path(value: &str) -> bool {
    !value.contains(['\\', ':'])
        && !value.chars().any(char::is_control)
        && value.split('/').all(|p| !matches!(p, "" | "." | ".."))
}

fn is_commit(value: &str) -> bool {
    matches!(value.len(), 40 | 64) && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn optional(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(data) => Ok(Some(data)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("cannot read {}", path.display())),
    }
}

impl<'a> Request<'a> {
    fn new(options: &'a SnapshotOptions) -> Result<Self> {
        let name = options
            .revision
            .as_deref()
            .unwrap_or_else(|| options.backend.default_revision());
        ensure!(
            valid_path(&options.repo_id) && options.repo_id.trim() == options.repo_id,
            "invalid repository ID"
        );
        ensure!(
            valid_path(name) && !name.trim().is_empty(),
            "invalid revision"
        );
        let repo = options
            .cache_root
            .join(options.kind.segment())
            .join(options.repo_id.replace('/', "--"));
        Ok(Self {
            options,
            repo,
            name,
            include: globs(&options.include)?,
            exclude: globs(&options.exclude)?,
        })
    }

    fn index(&self) -> PathBuf {
        self.repo
            .join(".modelhub-snapshots")
            .join(self.options.backend.segment())
    }

    fn pin(&self) -> PathBuf {
        // Branch names may contain slashes or differ only by case.
        self.index()
            .join(format!("{:x}.ref", Sha256::digest(self.name)))
    }

    fn commit(&self) -> Result<Option<String>> {
        if is_commit(self.name) {
            return Ok(Some(self.name.to_ascii_lowercase()));
        }
        let pin = optional(&self.pin())?;
        ensure!(
            pin.as_deref().is_none_or(is_commit),
            "invalid cached snapshot pin"
        );
        Ok(pin)
    }

    fn select(&self, entry: &BackendManifest) -> Result<Snapshot> {
        let mut files = Vec::new();
        let mut seen = vec![false; self.include.len()];
        let mut matches = Vec::new();
        for path in entry.files.keys() {
            ensure!(valid_path(path), "invalid snapshot path {path:?}");
            self.include.matches_into(path, &mut matches);
            for &index in &matches {
                seen[index] = true;
            }
            if (self.include.is_empty() || !matches.is_empty()) && !self.exclude.is_match(path) {
                files.push(path.clone());
            }
        }
        if let Some(i) = seen.iter().position(|hit| !hit) {
            anyhow::bail!(
                "no files match required pattern {:?}",
                self.options.include[i]
            );
        }
        ensure!(!files.is_empty(), "no files match the snapshot selection");
        Ok(Snapshot {
            path: snapshot_root(&self.repo, self.options.backend, &entry.revision),
            revision: entry.revision.clone(),
            files,
        })
    }

    fn cached(&self) -> Result<Option<Snapshot>> {
        if !super::has_repo_marker(&self.repo, &self.options.repo_id)?
            && self.repo.join(super::MANIFEST_FILE).try_exists()?
        {
            let key = self.options.repo_id.replace('/', "--");
            ensure!(
                key.split_once("--") == self.options.repo_id.split_once('/'),
                "ambiguous cached repository ID"
            );
        }
        let Some(commit) = self.commit()? else {
            return Ok(None);
        };
        let inventory = self.index().join(format!("{commit}.json"));
        let entry: BackendManifest = if let Some(data) = optional(&inventory)? {
            serde_json::from_str(&data)?
        } else {
            // Reuse an existing full download at an exact commit without
            // assuming an arbitrary single-file cache is a complete listing.
            let Some(entry) = read_repo_manifest(&self.repo)
                .filter(|m| m.kind == self.options.kind)
                .and_then(|mut m| m.backends.remove(self.options.backend.segment()))
                .filter(|e| e.revision == commit)
            else {
                return Ok(None);
            };
            entry
        };
        ensure!(
            entry.revision == commit,
            "snapshot inventory revision mismatch"
        );
        let selected = self.select(&entry)?;
        for path in &selected.files {
            match fs::metadata(selected.path.join(path)) {
                Ok(meta) if meta.is_file() && meta.len() == entry.files[path] => {}
                Ok(_) => return Ok(None),
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(selected))
    }

    async fn fetch(&self) -> Result<Snapshot> {
        let opt = self.options;
        let (client, manifest) = self.remote().await?;
        let entry = BackendManifest::from_manifest(&manifest);
        let selected = self.select(&entry)?;
        let total = selected
            .files
            .iter()
            .try_fold(0u64, |n, path| n.checked_add(entry.files[path]))
            .context("snapshot too large")?;
        super::ensure_repo_markers(&self.repo, &opt.repo_id)?;
        let bar = crate::progress::bar(opt.progress, opt.repo_id.clone(), Some(total));
        let tasks = selected.files.iter().map(|path| {
            let remote = &manifest.files[path];
            let target = selected.path.join(path);
            let client = &client;
            let bar = &bar;
            async move {
                let exists = target.try_exists()?;
                if exists && target.is_file() && target.metadata()?.len() == remote.size {
                    let (sha, git) = super::digest_file(&target, remote.size)?;
                    if remote.sha256.as_ref().is_none_or(|s| s == &sha)
                        && remote.git_blob_id.as_ref().is_none_or(|s| s == &git)
                    {
                        bar.inc(remote.size);
                        return Ok(());
                    }
                }
                let (blob, _, _) =
                    materialize(remote, &opt.repo_id, &opt.cache_root, client, bar).await?;
                ensure!(
                    blob.metadata()?.len() == remote.size,
                    "incorrect size for {path}"
                );
                if exists {
                    super::replace_artifact(&blob, &target)?;
                } else {
                    link_artifact(&blob, &target)?;
                }
                Ok::<_, anyhow::Error>(())
            }
        });
        futures_util::stream::iter(tasks)
            .buffer_unordered(opt.jobs)
            .try_collect::<()>()
            .await?;
        bar.finish_and_clear();
        self.record(entry)?;
        Ok(selected)
    }

    fn record(&self, entry: BackendManifest) -> Result<()> {
        let index = self.index();
        fs::create_dir_all(&index)?;
        let commit = entry.revision.clone();
        publish_record(
            &index.join(format!("{commit}.json")),
            &serde_json::to_vec(&entry)?,
        )?;
        // list --check must count the *whole* repository even for a subset.
        let mut repo = read_repo_manifest(&self.repo).unwrap_or_else(|| RepoManifest {
            version: 1,
            kind: self.options.kind,
            backends: std::collections::BTreeMap::new(),
        });
        // Preserve the inventory of an older full download. A subset at
        // another commit has its own index and must not invalidate that one.
        let backend = self.options.backend.segment();
        if repo
            .backends
            .get(backend)
            .is_none_or(|old| old.revision == commit)
        {
            repo.backends.insert(backend.to_owned(), entry);
            publish_record(
                &self.repo.join(super::MANIFEST_FILE),
                &serde_json::to_vec_pretty(&repo)?,
            )?;
        }
        if !is_commit(self.name) {
            publish_record(&self.pin(), commit.as_bytes())?;
        }
        Ok(())
    }

    async fn remote(&self) -> Result<(reqwest::Client, Manifest)> {
        let opt = self.options;
        let pin = self.commit()?;
        let revision = pin.as_deref().unwrap_or(self.name);
        let (client, mut manifest) = match opt.backend {
            Backend::HuggingFace => {
                let client = huggingface_client()?;
                let manifest =
                    huggingface_manifest(&client, opt.kind, &opt.repo_id, revision).await?;
                (client, manifest)
            }
            Backend::ModelScope => {
                let client = crate::modelscope::client::http_client()?;
                let commit = if is_commit(revision) {
                    revision.to_owned()
                } else {
                    modelscope_commit(&client, opt, revision).await?
                };
                let manifest =
                    modelscope_manifest(&client, opt.kind, &opt.repo_id, &commit).await?;
                (client, manifest)
            }
        };
        ensure!(
            is_commit(&manifest.revision),
            "hub did not return a full commit ID"
        );
        manifest.revision.make_ascii_lowercase();
        ensure!(
            pin.is_none_or(|expected| expected == manifest.revision),
            "hub returned a different commit"
        );
        Ok((client, manifest))
    }
}

// Per-file revisions in a tree can belong to different commits. Resolve the
// branch or tag before requesting the first page of the tree.
async fn modelscope_commit(
    client: &reqwest::Client,
    options: &SnapshotOptions,
    name: &str,
) -> Result<String> {
    let url = format!(
        "{}/api/v1/{}/{}/revisions",
        super::ms_base_url(),
        options.kind.segment(),
        super::encode_path(&options.repo_id)
    );
    let response = client
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .json::<serde_json::Value>()
        .await?;
    ensure!(
        response["Success"] != false,
        "ModelScope revision listing failed"
    );
    let map = &response["Data"]["RevisionMap"];
    let commit = ["Branches", "Tags"]
        .iter()
        .filter_map(|group| map[group].as_array())
        .flatten()
        .find(|item| item["Revision"] == name)
        .and_then(|item| item["Sha"].as_str())
        .filter(|id| is_commit(id))
        .with_context(|| {
            format!("cannot resolve ModelScope revision {name} to a commit, pass a full commit ID")
        })?;
    Ok(commit.to_ascii_lowercase())
}
