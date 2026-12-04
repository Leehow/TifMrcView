// Included only by the Pro desktop build, alongside desktop.rs.

#[tauri::command]
fn close_pro_window(window: WebviewWindow) -> CmdResult<()> { window.destroy().map_err(err) }

#[tauri::command]
async fn pick_merge_project(app: AppHandle) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    app.dialog().file().add_filter("TifMrcView 合成工程", &["tmvmerge"])
        .blocking_pick_file().and_then(|f| f.into_path().ok()).map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command]
fn activate_document(window: WebviewWindow, state: State<'_, AppState>, token: u64) -> CmdResult<()> {
    let image = state.documents.get(window.label(), token).ok_or("stale")?;
    state.current.lock().unwrap().insert(window.label().to_string(), image.clone());
    state.showing.lock().unwrap().insert(window.label().to_string(), image.info().path.clone());
    state.side.lock().unwrap().remove(window.label());
    Ok(())
}

#[tauri::command]
fn close_document(window: WebviewWindow, state: State<'_, AppState>, token: u64) -> CmdResult<()> {
    // A window cannot release a different window's sources.
    if state.documents.get(window.label(), token).is_none() { return Err("stale".into()); }
    let mut current = state.current.lock().unwrap();
    if current.get(window.label()).is_some_and(|image| image.token == token) {
        current.remove(window.label());
        state.showing.lock().unwrap().remove(window.label());
        state.side.lock().unwrap().remove(window.label());
    }
    drop(current);
    state.documents.remove(window.label(), token);
    state.documents.rebalance(mem::cache_budget());
    prune_labels(&state);
    Ok(())
}

/// Open a merge source without replacing the active image or its annotations.
#[tauri::command]
async fn open_layer_source(window: WebviewWindow, state: State<'_, AppState>, path: String, series: usize) -> CmdResult<Opened> {
    if let Some(image) = state.documents.all().into_iter().find(|image|
        image.info().path == path && image.info().series_index == series && state.documents.get(window.label(), image.token).is_some()) {
        return Ok(Opened { token: image.token, info: image.info().clone() });
    }
    let token = state.next_token.fetch_add(1, Ordering::Relaxed) + 1;
    let budget = mem::cache_budget() / (state.documents.all().len() + 1);
    let image = blocking(move || Ok(OpenImage::new(token, formats::open_series(Path::new(&path), series)?, budget))).await?;
    let info = image.info().clone();
    // Share the close/open lock so a closed window cannot acquire orphan sources.
    let current = state.current.lock().unwrap();
    if window.app_handle().get_webview_window(window.label()).is_none() { return Err("window closed".into()); }
    state.documents.keep(window.label(), image);
    drop(current);
    state.documents.rebalance(mem::cache_budget());
    Ok(Opened { token, info })
}

#[tauri::command]
fn read_merge_project(state: State<'_, AppState>, path: String) -> CmdResult<serde_json::Value> {
    if std::fs::metadata(&path).map_err(err)?.len() > 4 * 1024 * 1024 { return Err("合成工程文件过大".into()); }
    let project: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).map_err(err)?).map_err(err)?;
    if project["format"] != "tifmrcview-merge" || project["version"] != 1 { return Err("不支持的合成工程格式或版本".into()); }
    state.save_paths.allow(&path);
    Ok(project)
}

#[tauri::command]
async fn create_merge_project(window: WebviewWindow, state: State<'_, AppState>, app: AppHandle, token: u64, project: serde_json::Value) -> CmdResult<String> {
    let source = state.documents.get(window.label(), token).ok_or("stale")?;
    let source = PathBuf::from(&source.info().path);
    let fallback = app.path().app_data_dir().ok().map(|p| p.join("merge-projects"));
    let path = blocking(move || crate::merge_project::create(&source, fallback.as_deref(), &project)).await?;
    let path = path.to_string_lossy().into_owned();
    state.save_paths.allow(&path);
    Ok(path)
}

#[tauri::command]
async fn save_merge_project(state: State<'_, AppState>, path: String, project: serde_json::Value) -> CmdResult<()> {
    if !state.save_paths.allowed(&path) { return Err("请选择工程保存位置".into()); }
    blocking(move || crate::merge_project::save(Path::new(&path), &project)).await
}

#[tauri::command]
async fn save_merged_image(state: State<'_, AppState>, request: tauri::ipc::Request<'_>) -> CmdResult<()> {
    let tauri::ipc::InvokeBody::Raw(data) = request.body() else { return Err("expected PNG body".into()); };
    let path = request.headers().get("x-path").and_then(|v| v.to_str().ok()).map(percent_decode).ok_or("missing path")?;
    if !state.save_paths.allowed(&path) { return Err("请选择图像保存位置".into()); }
    let data = data.clone();
    blocking(move || {
        let bytes = crate::merge_export::encode(Path::new(&path), &data)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }).await
}

/// The page's answer to an agent's call (app_control.rs, ui/pro/agent.js).
#[tauri::command]
fn agent_reply(pending: State<'_, std::sync::Arc<crate::app_control::server::Pending>>, id: u64, reply: serde_json::Value) -> bool {
    pending.answer(id, reply)
}

/// What the "AI 助手" dialog shows: how an agent starts `tmv` from this app.
#[tauri::command]
fn agent_info() -> serde_json::Value {
    let exe = std::env::current_exe().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    serde_json::json!({
        "exe": exe,
        "running": crate::app_control::read_endpoint().is_some_and(|e| e.pid == std::process::id()),
        "link": crate::app_control::tmv_link().map(|p| p.to_string_lossy().into_owned()),
        // Tests start the app with TMV_AGENT_ALLOW=always so no one has to click 允许.
        "envAllow": std::env::var("TMV_AGENT_ALLOW").ok(),
        "linked": crate::app_control::tmv_link().and_then(|p| std::fs::canonicalize(p).ok()) == std::env::current_exe().ok().and_then(|p| std::fs::canonicalize(p).ok()),
    })
}

/// The recorded `tmv` jobs (jobs.rs) the window shows: running ones and
/// those that ended in the last `minutes`.
#[tauri::command]
async fn agent_jobs(minutes: Option<u64>) -> Vec<serde_json::Value> {
    let recent = std::time::Duration::from_secs(minutes.unwrap_or(30) * 60);
    tauri::async_runtime::spawn_blocking(move || crate::jobs::list(Some(recent)).into_iter().map(|mut v| {
        // The window needs the outputs, not the whole result.
        if let Some(o) = v.as_object_mut() {
            o.remove("args");
            // The numbers for agents stay in the record (`agent_job`); the window shows the summaries.
            if let Some(steps) = o.get_mut("steps").and_then(|s| s.as_array_mut()) {
                steps.iter_mut().filter_map(|s| s.as_object_mut()).for_each(|s| {
                    s.remove("metrics");
                });
            }
            if let Some(r) = o.get_mut("result").and_then(|r| r.as_object_mut()) {
                r.retain(|k, _| matches!(k.as_str(), "ok" | "error" | "hint" | "needsChoice" | "open"));
            }
        }
        v
    }).collect()).await.unwrap_or_default()
}

/// The table of every tmv option, or of the numbers each step reports
/// (`tmv params`): what an agent may turn and what comes back.
#[tauri::command]
fn agent_params(command: Option<String>, metrics: Option<bool>) -> serde_json::Value {
    crate::params::json_for(command.as_deref(), metrics == Some(true))
}

/// One recorded job in full (`tmv jobs --id`).
#[tauri::command]
async fn agent_job(id: String) -> CmdResult<serde_json::Value> {
    tauri::async_runtime::spawn_blocking(move || crate::jobs::get(&id, 15)).await.map_err(err)?.map_err(err)
}

/// A `tmv` job's newest picture (jobs.rs `frame_path`): the section it is
/// making in live_picture's format, or a PNG (`png`), so the window draws it
/// as when the job runs inside it.
#[tauri::command]
async fn agent_job_frame(id: String, png: bool) -> tauri::ipc::Response {
    let bytes = tauri::async_runtime::spawn_blocking(move || crate::jobs::frame_path(&id, png).and_then(|p| std::fs::read(p).ok()).unwrap_or_default()).await.unwrap_or_default();
    tauri::ipc::Response::new(bytes)
}

/// Stops a running `tmv` job from the window.
#[tauri::command]
async fn agent_job_cancel(id: String) -> CmdResult<serde_json::Value> {
    tauri::async_runtime::spawn_blocking(move || crate::jobs::cancel(&id)).await.map_err(err)?.map_err(err)
}

/// Puts a `tmv` command (a link to this app) where the shell finds it.
#[tauri::command]
fn agent_install_tmv() -> CmdResult<String> {
    crate::app_control::install_tmv_link().map(|p| p.to_string_lossy().into_owned()).map_err(err)
}

/// Paints marks given as numbers into the open image's labels (label_marks.rs); undoable.
#[tauri::command]
async fn labels_marks(app: AppHandle, token: u64, marks: crate::label_marks::Marks) -> CmdResult<serde_json::Value> {
    let state = app.state::<AppState>();
    let e = labels_entry(&state, token)?;
    let img = current(&state, token)?;
    let app2 = app.clone();
    blocking(move || {
        let sam = app2.state::<crate::sam::Sam>();
        let mut e = e.lock().unwrap();
        let (zs, layers) = crate::label_marks::apply(&mut e.labels, &img, &sam, token, &marks)?;
        let st = labels_state(&e, zs);
        Ok(serde_json::json!({"state": st, "layers": layers}))
    })
    .await
}

/// A picture of slice `z` of the open image with a coordinate grid and its
/// label layers, for an agent (look.rs, the same as `tmv look`); the PNG's path.
#[tauri::command]
async fn agent_look(state: State<'_, AppState>, token: u64, z: usize, region: Option<[usize; 4]>, size: Option<usize>) -> CmdResult<serde_json::Value> {
    let img = current(&state, token)?;
    let labels = labels_entry(&state, token).ok();
    blocking(move || {
        let guard = labels.as_ref().map(|e| e.lock().unwrap());
        let (png, mut meta) = crate::look::look(&img, guard.as_ref().map(|e| &e.labels), z, region, size.unwrap_or(1024))?;
        let out = crate::look::out_path(&img.info().name, z);
        std::fs::write(&out, png)?;
        meta["png"] = serde_json::json!(out);
        Ok(meta)
    })
    .await
}
