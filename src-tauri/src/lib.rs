// Copyright 2026 Mesh2BRep Studio Contributors
// Licensed under the Apache License, Version 2.0

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};

struct EngineState {
    url: String,
    data_dir: PathBuf,
    child: Mutex<Option<Child>>,
}

#[tauri::command]
fn get_engine_url(state: tauri::State<'_, EngineState>) -> String {
    state.url.clone()
}

#[cfg(target_os = "windows")]
fn win32_save_file_dialog(suggested_name: &str, ext_hint: &str) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    #[repr(C)]
    #[allow(non_snake_case)]
    struct OPENFILENAMEW {
        lStructSize: u32,
        hwndOwner: *mut std::ffi::c_void,
        hInstance: *mut std::ffi::c_void,
        lpstrFilter: *const u16,
        lpstrCustomFilter: *mut u16,
        nMaxCustFilter: u32,
        nFilterIndex: u32,
        lpstrFile: *mut u16,
        nMaxFile: u32,
        lpstrFileTitle: *mut u16,
        nMaxFileTitle: u32,
        lpstrInitialDir: *const u16,
        lpstrTitle: *const u16,
        Flags: u32,
        nFileOffset: u16,
        nFileExtension: u16,
        lpstrDefExt: *const u16,
        lCustData: isize,
        lpfnHook: *mut std::ffi::c_void,
        lpTemplateName: *const u16,
        pvReserved: *mut std::ffi::c_void,
        dwReserved: u32,
        FlagsEx: u32,
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetSaveFileNameW(lpofn: *mut OPENFILENAMEW) -> i32;
    }

    let filter_str = match ext_hint {
        "step" | "stp" => "STEP CAD 模型 (*.step;*.stp)\0*.step;*.stp\0所有文件 (*.*)\0*.*\0\0",
        "png" => "PNG 四视图截图 (*.png)\0*.png\0所有文件 (*.*)\0*.*\0\0",
        "json" => "JSON 报告 (*.json)\0*.json\0所有文件 (*.*)\0*.*\0\0",
        _ => "所有文件 (*.*)\0*.*\0\0",
    };
    let filter_w: Vec<u16> = filter_str.encode_utf16().collect();
    let title_w: Vec<u16> = "导出文件 — Mesh2BRep Studio\0".encode_utf16().collect();
    let def_ext_w: Vec<u16> = format!("{ext_hint}\0").encode_utf16().collect();

    let mut file_buf = vec![0u16; 4096];
    for (i, ch) in suggested_name.encode_utf16().take(file_buf.len() - 1).enumerate() {
        file_buf[i] = ch;
    }

    // OFN_OVERWRITEPROMPT (0x2) | OFN_NOCHANGEDIR (0x8) | OFN_PATHMUSTEXIST (0x800) | OFN_EXPLORER (0x80000)
    let flags: u32 = 0x0000_0002 | 0x0000_0008 | 0x0000_0800 | 0x0008_0000;

    let mut ofn = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        hwndOwner: std::ptr::null_mut(),
        hInstance: std::ptr::null_mut(),
        lpstrFilter: filter_w.as_ptr(),
        lpstrCustomFilter: std::ptr::null_mut(),
        nMaxCustFilter: 0,
        nFilterIndex: 1,
        lpstrFile: file_buf.as_mut_ptr(),
        nMaxFile: file_buf.len() as u32,
        lpstrFileTitle: std::ptr::null_mut(),
        nMaxFileTitle: 0,
        lpstrInitialDir: std::ptr::null(),
        lpstrTitle: title_w.as_ptr(),
        Flags: flags,
        nFileOffset: 0,
        nFileExtension: 0,
        lpstrDefExt: if ext_hint.is_empty() { std::ptr::null() } else { def_ext_w.as_ptr() },
        lCustData: 0,
        lpfnHook: std::ptr::null_mut(),
        lpTemplateName: std::ptr::null(),
        pvReserved: std::ptr::null_mut(),
        dwReserved: 0,
        FlagsEx: 0,
    };

    let ok = unsafe { GetSaveFileNameW(&mut ofn) };
    if ok == 0 {
        return None;
    }
    let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    Some(PathBuf::from(OsString::from_wide(&file_buf[..end])))
}

#[tauri::command]
async fn export_file_dialog(
    state: tauri::State<'_, EngineState>,
    src_path: String,
    suggested_name: Option<String>,
) -> Result<String, String> {
    let data_dir = state.data_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let src_raw = PathBuf::from(&src_path);
        let src_resolved = if src_raw.is_absolute() {
            src_raw
        } else {
            data_dir.parent().unwrap_or(&data_dir).join(&src_raw)
        };
        let src_canon = std::fs::canonicalize(&src_resolved)
            .map_err(|e| format!("找不到源文件: {e}"))?;
        let data_canon = std::fs::canonicalize(&data_dir)
            .map_err(|e| format!("数据目录不可用: {e}"))?;
        if !src_canon.starts_with(&data_canon) {
            return Err("安全限制：仅允许导出 studio_data 内的生成文件".to_string());
        }

        let default_name = suggested_name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                src_canon
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "export.step".to_string())
            });
        let ext = PathBuf::from(&default_name)
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();

        #[cfg(target_os = "windows")]
        let dst_opt = win32_save_file_dialog(&default_name, &ext);

        #[cfg(not(target_os = "windows"))]
        let dst_opt = {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            let dl = PathBuf::from(&home).join("Downloads");
            let base = if dl.exists() { dl } else { PathBuf::from(&home) };
            Some(base.join(&default_name))
        };

        let Some(dst) = dst_opt else {
            return Ok("cancelled".to_string());
        };
        std::fs::copy(&src_canon, &dst).map_err(|e| format!("写入文件失败: {e}"))?;
        Ok(dst.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| format!("导出任务异常: {e}"))?
}

fn pick_loopback_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18765)
}

fn find_project_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("engine").join("cli.py").exists() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("engine").join("cli.py").exists() {
                return anc.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn spawn_local_engine(port: u16, root: &PathBuf, data_dir: &PathBuf) -> Option<Child> {
    let mut py = std::env::var("MESH2BREP_PYTHON").unwrap_or_default();
    let mut extra_pp = std::env::var("MESH2BREP_EXTRA_PYTHONPATH").unwrap_or_default();

    // Optional gitignored local `studio.config.json` so portable installs need zero hardcoded paths
    let cfg_path = root.join("studio.config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if py.is_empty() {
                if let Some(s) = v.get("python_exe").and_then(|x| x.as_str()) {
                    py = s.to_string();
                }
            }
            if extra_pp.is_empty() {
                if let Some(s) = v.get("extra_pythonpath").and_then(|x| x.as_str()) {
                    extra_pp = s.to_string();
                }
            }
        }
    }
    if py.is_empty() {
        let bundled = root.join("python_runtime").join("python.exe");
        if bundled.exists() {
            py = bundled.to_string_lossy().to_string();
        } else {
            py = "python".to_string();
        }
    }

    let _ = std::fs::create_dir_all(data_dir);
    let log_path = data_dir.join("engine_tauri.log");
    let stdout_cfg = std::fs::File::create(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let stderr_cfg = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = Command::new(py);
    cmd.current_dir(root)
        .args([
            "-m",
            "engine.cli",
            "--data-dir",
            &data_dir.to_string_lossy(),
            "serve",
            "--port",
            &port.to_string(),
        ])
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(stdout_cfg)
        .stderr(stderr_cfg);
    if !extra_pp.is_empty() {
        cmd.env("MESH2BREP_EXTRA_PYTHONPATH", extra_pp);
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn().ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = pick_loopback_port();
    let root = find_project_root();
    let data_dir = root.join("studio_data");
    let mut child = spawn_local_engine(port, &root, &data_dir);
    if let Some(ref mut c) = child {
        let addr: SocketAddr = ([127, 0, 0, 1], port).into();
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            if TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok() {
                break;
            }
            if let Ok(Some(_)) = c.try_wait() {
                break;
            }
            std::thread::sleep(Duration::from_millis(120));
        }
    }

    let state = EngineState {
        url: format!("http://127.0.0.1:{port}"),
        data_dir,
        child: Mutex::new(child),
    };

    let app = tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![get_engine_url, export_file_dialog])
        .build(tauri::generate_context!())
        .expect("error while building Mesh2BRep Studio");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(st) = app_handle.try_state::<EngineState>() {
                if let Ok(mut guard) = st.child.lock() {
                    if let Some(mut c) = guard.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
            }
        }
    });
}
