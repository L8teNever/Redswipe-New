//! PimpBunny-Anbindung: Listen und Suche über den Server-Browser, Videos als MP4.

use serde_json::Value;

use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Duration, Instant},
};

use crate::browser;

static VIDEOS: Mutex<Option<HashMap<String, (Instant, Value)>>> = Mutex::new(None);
static CACHE: Mutex<Option<HashMap<String, (Instant, Vec<Value>)>>> = Mutex::new(None);

/// Holt die Videoliste oder Suchergebnisse von PimpBunny über den Server-Browser.
pub async fn list(page: u32, q: Option<&str>) -> Result<Vec<Value>, browser::BrowserError> {
    let q_clean = q.map(str::trim).filter(|s| !s.is_empty());
    let url = match q_clean {
        Some(query) => {
            let enc = urlencoding::encode(query);
            if page <= 1 {
                format!("https://pimpbunny.com/search/{enc}/")
            } else {
                format!("https://pimpbunny.com/search/{enc}/{page}/")
            }
        }
        None => {
            if page <= 1 {
                "https://pimpbunny.com/videos/".to_string()
            } else {
                format!("https://pimpbunny.com/videos/{page}/")
            }
        }
    };
    Ok(fetch(&url).await?.0)
}

/// Gültiger Creator-Pfad in der App: `/pb/onlyfans-creators/name` (oder `/pb/models/…`, `/pb/male-models/…`).
pub fn valid_user_path(p: &str) -> bool {
    let Some(rest) = ["/pb/onlyfans-creators/", "/pb/models/", "/pb/male-models/"].iter().find_map(|pre| p.strip_prefix(pre)) else {
        return false;
    };
    !rest.is_empty() && rest.len() <= 100 && rest.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Alle Videos eines Creators (Seite für Seite) samt Name, Bild und Anzahl.
/// Sortierung wie in der App: leer = Neueste, `views` = meiste Aufrufe, `top` = beste Bewertung.
pub async fn user(path: &str, page: u32, sort: Option<&str>) -> Result<(Vec<Value>, Value), browser::BrowserError> {
    if !valid_user_path(path) {
        return Err(browser::BrowserError::Failed("Ungültiger Creator".into()));
    }
    let site = path.trim_start_matches("/pb");
    let by = match sort {
        Some("views") => "?sort_by=video_viewed",
        Some("top") => "?sort_by=rating",
        _ => "",
    };
    let url = if page <= 1 { format!("https://pimpbunny.com{site}/{by}") } else { format!("https://pimpbunny.com{site}/{page}/{by}") };
    fetch(&url).await
}

static INFO: Mutex<Option<HashMap<String, Value>>> = Mutex::new(None);

/// Seite im Server-Browser laden und die Kacheln auslesen, 5 Minuten zwischengespeichert.
async fn fetch(url: &str) -> Result<(Vec<Value>, Value), browser::BrowserError> {
    let url = url.to_string();
    let info_of = |u: &str| INFO.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(u).cloned())).unwrap_or(Value::Null);
    if let Some((t, v)) = CACHE.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(&url).cloned())) {
        if t.elapsed() < Duration::from_secs(300) {
            return Ok((v, info_of(&url)));
        }
    }

    let js = r#"(async()=>{
        if (!document.cookie.includes('is_age_ok')) {
            document.cookie = 'is_age_ok=1; path=/; max-age=31536000';
            const btn = document.querySelector('[class*="age-verification"] a, [class*="age-verification"] button');
            if (btn) btn.click();
        }
        // Creator-Seite: nur die eigene Videoliste, nicht die Empfehlungen darunter
        const creator = /^\/(onlyfans-creators|models|male-models)\/[^/]+/.test(location.pathname);
        const cPath = creator ? '/pb' + location.pathname.match(/^\/(onlyfans-creators|models|male-models)\/[^/]+/)[0] : '';
        const cName = creator ? ((document.querySelector('h1') || {}).innerText || '').trim() : '';
        const extract = () => {
        const list = [];
        // Seite gibt es nicht (z. B. Seite 2 bei wenigen Videos): PimpBunny zeigt dann fremde Videos
        if (/^page not found/i.test(document.title)) return list;
        const cre = /^\/(onlyfans-creators|models|male-models)\/[^/]+/;
        document.querySelectorAll('a[href*="/videos/"]').forEach(a => {
            const href = a.getAttribute('href');
            if (!href || href === '/videos/' || href.includes('/search/') || href.includes('/categories/')) return;
            const m = href.match(/\/videos?\/([^/?#]+)/);
            if (!m) return;
            const img = a.querySelector('img');
            if (!img) return;
            // Kachel = größter Vorfahr, der nur dieses eine Video enthält
            let card = a;
            while (card.parentElement && card.parentElement !== document.body && card.parentElement.querySelectorAll('a[href*="/videos/"] img').length <= 1) card = card.parentElement;
            const title = (a.getAttribute('title') || (a.querySelector('[title]') || {}).title || img.getAttribute('alt') || a.innerText).trim();
            const dur = ((card.querySelector('[class*="duration"], [class*="time"], time') || {}).innerText || '').split('\n')[0];
            // Erster verlinkter Creator der Kachel (bei Collabs stehen mehrere da)
            const mls = [...card.querySelectorAll('a[href]')].map(x => { try { const pm = new URL(x.href, location.href).pathname.match(cre); return pm ? { a: x, path: '/pb' + pm[0] } : null; } catch (e) { return null; } }).filter(Boolean);
            const named = mls.find(x => (x.a.innerText || '').trim()) || mls[0];
            let uploader = named ? named.a.innerText : '';
            let upath = named ? named.path : '';
            if (creator && cName) {
                // Creator-Seite: Empfehlungen anderer Creator weglassen
                if (mls.length && !mls.some(x => x.path === cPath)) return;
                uploader = cName; upath = cPath;
            }
            const views = (card.querySelector('[class*="views"]') || {}).innerText || '';
            const attrUrl = (el, re) => { for (const at of el.attributes) { if (/^https?:\/\//.test(at.value) && re.test(at.value)) return at.value; } return ''; };
            let thumb = attrUrl(img, /\.(jpe?g|webp|png|avif)/i);
            if (!thumb && img.src && !img.src.startsWith('data:')) thumb = img.src;
            let preview = attrUrl(a, /\.mp4/i) || attrUrl(img, /\.mp4/i);
            if (!preview) { const pe = card.querySelector('[data-preview-url], [data-preview], [data-video], video'); if (pe) preview = attrUrl(pe, /\.mp4/i) || ''; }
            list.push({
                key: 'pb:' + m[1],
                title,
                thumb: thumb.replace(/\?.*$/, ''),
                duration: dur.trim().replace(/\s+/g, ' '),
                uploader: uploader.trim().replace(/\s+/g, ' '),
                upath,
                views: views.trim(),
                preview,
                src: 'pb'
            });
        });
        const unique = [];
        const seen = new Set();
        for (const x of list) {
            if (!seen.has(x.key)) { seen.add(x.key); unique.push(x); }
        }
        return unique;
        };
        // Bot-Sperre (Rechenaufgabe) abwarten: so lange prüfen, bis die Kacheln da sind
        let items = extract();
        // Creator-Seite hinter der letzten Seite: Überschrift da, aber keine Videoliste
        for (let i = 0; i < 40 && !items.length && !(creator && cName && i > 6) && !/^page not found/i.test(document.title); i++) { await new Promise(r => setTimeout(r, 500)); items = extract(); }
        // Vorschaubilder liegen hinter der Bot-Sperre: im Browser holen, verkleinern und einbetten
        const shrink = async (it) => {
            if (!it.thumb) return;
            try {
                const r = await fetch(it.thumb, { credentials: 'include' });
                if (!r.ok) return;
                const bmp = await createImageBitmap(await r.blob());
                const w = Math.min(420, bmp.width), h = Math.round(bmp.height * w / bmp.width);
                const c = document.createElement('canvas'); c.width = w; c.height = h;
                c.getContext('2d').drawImage(bmp, 0, 0, w, h);
                it.thumb = c.toDataURL('image/jpeg', 0.72);
            } catch (e) { it.thumb = ''; }
        };
        const queue = items.slice();
        await Promise.all(Array.from({ length: 6 }, async () => { for (let it; (it = queue.shift());) await shrink(it); }));
        const info = {};
        if (creator && !/^page not found/i.test(document.title)) {
            info.name = ((document.querySelector('h1') || {}).innerText || '').trim();
            const av = document.querySelector('img[src*="/contents/models/"]');
            if (av) { const x = { thumb: av.getAttribute('src') || '' }; await shrink(x); info.avatar = x.thumb; }
            const n = (document.body.innerText.match(/(\d[\d.,]*)\s*\n?\s*Videos?\b/i) || [])[1];
            if (n) info.stats = [{ l: 'Videos', v: n }];
        }
        const notfound = /^page not found/i.test(document.title);
        return { ok: true, items, info, notfound, title: document.title };
    })()"#;

    let _permit = PAGES.acquire().await.map_err(|e| browser::BrowserError::Failed(e.to_string()))?;
    let mut items = Vec::new();
    let mut info = Value::Null;
    for _ in 0..2 {
        let v = browser::eval_in_page(&url, js).await?;
        items = v["items"].as_array().cloned().unwrap_or_default();
        info = v["info"].clone();
        // Creator-Seite hinter der letzten Seite ist leer: kein zweiter Versuch
        if !items.is_empty() || v["notfound"].as_bool() == Some(true) || info["name"].as_str().is_some_and(|n| !n.is_empty()) {
            break;
        }
    }
    if !items.is_empty() {
        if let Ok(mut g) = CACHE.lock() {
            let m = g.get_or_insert_with(HashMap::new);
            if m.len() > 40 {
                m.clear();
            }
            m.insert(url.clone(), (Instant::now(), items.clone()));
        }
        if let Ok(mut g) = INFO.lock() {
            let m = g.get_or_insert_with(HashMap::new);
            if m.len() > 40 {
                m.clear();
            }
            m.insert(url, info.clone());
        }
    }
    Ok((items, info))
}

/// Löst einen `get_file`-Link (Vorschau-Clip) auf den Speicher-Server auf, 20 Minuten zwischengespeichert.
pub async fn resolve_file(url: &str) -> Result<String, browser::BrowserError> {
    static FILES: Mutex<Option<HashMap<String, (Instant, String)>>> = Mutex::new(None);
    if let Some((t, v)) = FILES.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(url).cloned())) {
        if t.elapsed() < Duration::from_secs(1200) {
            return Ok(v);
        }
    }
    // Nacheinander auflösen: der Player fragt dieselbe Datei mehrfach gleichzeitig an.
    // Als eigene Aufgabe, damit ein abgebrochener Abruf den Tab im Browser trotzdem wieder schließt.
    static GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let owned = url.to_string();
    let v = tokio::spawn(async move {
        let _gate = GATE.lock().await;
        if let Some((t, v)) = FILES.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(&owned).cloned())) {
            if t.elapsed() < Duration::from_secs(1200) {
                return Ok(v);
            }
        }
        let v = match browser::resolve_redirect(&owned).await {
            Ok(v) => v,
            Err(_) => browser::resolve_redirect(&owned).await?,
        };
        if let Ok(mut g) = FILES.lock() {
            let m = g.get_or_insert_with(HashMap::new);
            if m.len() > 500 {
                m.clear();
            }
            m.insert(owned, (Instant::now(), v.clone()));
        }
        Ok::<String, browser::BrowserError>(v)
    })
    .await
    .map_err(|e| browser::BrowserError::Failed(e.to_string()))??;
    Ok(v)
}

/// Höchstens zwei PimpBunny-Seiten gleichzeitig im Server-Browser: bei vielen Tabs auf einmal laden sie nicht fertig.
static PAGES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

/// Videoseite auflösen (Titel, Creator, Qualitäten), 10 Minuten zwischengespeichert, ein zweiter Versuch bei Fehler.
pub async fn video(key: &str) -> Result<Value, browser::BrowserError> {
    let hit = |k: &str| VIDEOS.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(k).cloned())).filter(|(t, _)| t.elapsed() < Duration::from_secs(600)).map(|(_, v)| v);
    if let Some(v) = hit(key) {
        return Ok(v);
    }
    let owned = key.to_string();
    tokio::spawn(async move {
        let _permit = PAGES.acquire().await.map_err(|e| browser::BrowserError::Failed(e.to_string()))?;
        if let Some(v) = hit(&owned) {
            return Ok(v);
        }
        let v = match browser::resolve_pb_video(&owned).await {
            Ok(v) => v,
            Err(_) => browser::resolve_pb_video(&owned).await?,
        };
        if let Ok(mut g) = VIDEOS.lock() {
            let m = g.get_or_insert_with(HashMap::new);
            if m.len() > 300 {
                m.clear();
            }
            m.insert(owned, (Instant::now(), v.clone()));
        }
        Ok::<Value, browser::BrowserError>(v)
    })
    .await
    .map_err(|e| browser::BrowserError::Failed(e.to_string()))?
}

// ---------- Eigene Likes, Favoriten und Abos (lokal, PimpBunny kennt hier kein Konto) ----------

use std::{env, path::PathBuf, sync::OnceLock};

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::json;

fn db() -> Result<&'static Mutex<Connection>, String> {
    static DB: OnceLock<Result<Mutex<Connection>, String>> = OnceLock::new();
    DB.get_or_init(|| {
        let path = PathBuf::from(env::var("VPN_DIR").unwrap_or_else(|_| "/vpn".into())).join("pb.sqlite");
        let c = Connection::open(path).map_err(|e| e.to_string())?;
        c.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS likes (key TEXT PRIMARY KEY, ts INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS favs (key TEXT PRIMARY KEY, item TEXT NOT NULL, ts INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS subs (name TEXT PRIMARY KEY, label TEXT NOT NULL, ts INTEGER NOT NULL);",
        )
        .map_err(|e| e.to_string())?;
        // Creator-Pfad zum Abo (ältere Datenbanken haben die Spalte noch nicht)
        let _ = c.execute("ALTER TABLE subs ADD COLUMN path TEXT NOT NULL DEFAULT ''", []);
        Ok(Mutex::new(c))
    })
    .as_ref()
    .map_err(|e| e.clone())
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn norm(name: &str) -> String {
    name.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Kachel eines Videos aus dem Listen-Zwischenspeicher.
fn cached_item(key: &str) -> Option<Value> {
    let g = CACHE.lock().ok()?;
    g.as_ref()?
        .values()
        .filter_map(|(t, v)| v.iter().find(|it| it["key"].as_str() == Some(key)).map(|it| (*t, it)))
        .max_by_key(|(t, _)| *t)
        .map(|(_, it)| it.clone())
}

/// Creator eines Videos: aus der Kachel, der Videoseite oder den Favoriten.
fn uploader_of(key: &str, meta: Option<&Value>) -> String {
    let from_item = |v: &Value| v["uploader"].as_str().unwrap_or("").trim().to_string();
    let mut name = cached_item(key).map(|v| from_item(&v)).unwrap_or_default();
    if name.is_empty() {
        if let Some(v) = VIDEOS.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(key.trim_start_matches("pb:")).cloned())) {
            name = v.1["uploader"]["name"].as_str().unwrap_or("").trim().to_string();
        }
    }
    if name.is_empty() {
        name = meta.map(from_item).unwrap_or_default();
    }
    name
}

/// Creator-Pfad eines Videos (`/pb/onlyfans-creators/…`), falls bekannt.
fn upath_of(key: &str, meta: Option<&Value>) -> String {
    let from_item = |v: &Value| v["upath"].as_str().unwrap_or("").to_string();
    let mut p = cached_item(key).map(|v| from_item(&v)).unwrap_or_default();
    if p.is_empty() {
        if let Some(v) = VIDEOS.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(key.trim_start_matches("pb:")).cloned())) {
            p = v.1["uploader"]["path"].as_str().unwrap_or("").to_string();
        }
    }
    if p.is_empty() {
        p = meta.map(from_item).unwrap_or_default();
    }
    if valid_user_path(&p) {
        p
    } else {
        String::new()
    }
}

/// Zustand eines Videos: Like, Favorit und ob dem Creator gefolgt wird.
pub fn state(key: &str, meta: Option<&Value>) -> Result<Value, String> {
    let c = db()?.lock().map_err(|e| e.to_string())?;
    let up: bool = c.query_row("SELECT 1 FROM likes WHERE key = ?1", [key], |_| Ok(true)).optional().map_err(|e| e.to_string())?.is_some();
    let fav: bool = c.query_row("SELECT 1 FROM favs WHERE key = ?1", [key], |_| Ok(true)).optional().map_err(|e| e.to_string())?.is_some();
    let who = uploader_of(key, meta);
    let sub: bool = !who.is_empty() && c.query_row("SELECT 1 FROM subs WHERE name = ?1", [norm(&who)], |_| Ok(true)).optional().map_err(|e| e.to_string())?.is_some();
    Ok(json!({ "ok": true, "up": up as u8, "down": 0, "fav": fav as u8, "sub": sub as u8, "sub_name": who }))
}

/// Like, Favorit oder Abo umschalten.
pub fn toggle(key: &str, action: &str, meta: Option<&Value>) -> Result<Value, String> {
    {
        let c = db()?.lock().map_err(|e| e.to_string())?;
        match action {
            "up" => {
                let n = c.execute("DELETE FROM likes WHERE key = ?1", [key]).map_err(|e| e.to_string())?;
                if n == 0 {
                    c.execute("INSERT INTO likes (key, ts) VALUES (?1, ?2)", params![key, now()]).map_err(|e| e.to_string())?;
                }
            }
            "fav" => {
                let n = c.execute("DELETE FROM favs WHERE key = ?1", [key]).map_err(|e| e.to_string())?;
                if n == 0 {
                    let mut item = cached_item(key).or_else(|| meta.cloned()).unwrap_or_else(|| json!({ "title": key }));
                    if let Some(o) = item.as_object_mut() {
                        o.insert("key".into(), json!(key));
                        o.insert("src".into(), json!("pb"));
                    }
                    let who = uploader_of(key, meta);
                    if !who.is_empty() {
                        item["uploader"] = json!(who);
                    }
                    c.execute("INSERT INTO favs (key, item, ts) VALUES (?1, ?2, ?3)", params![key, item.to_string(), now()]).map_err(|e| e.to_string())?;
                }
            }
            "sub" => {
                let who = uploader_of(key, meta);
                if who.is_empty() {
                    return Err("Creator dieses Videos ist nicht bekannt".into());
                }
                let n = c.execute("DELETE FROM subs WHERE name = ?1", [norm(&who)]).map_err(|e| e.to_string())?;
                if n == 0 {
                    let path = upath_of(key, meta);
                    c.execute("INSERT INTO subs (name, label, ts, path) VALUES (?1, ?2, ?3, ?4)", params![norm(&who), who, now(), path]).map_err(|e| e.to_string())?;
                }
            }
            _ => return Err("Unbekannte Aktion".into()),
        }
    }
    state(key, meta)
}

/// Eigene Favoriten, neueste zuerst, 32 je Seite.
pub fn favs(page: u32) -> Result<Vec<Value>, String> {
    let c = db()?.lock().map_err(|e| e.to_string())?;
    let mut st = c.prepare("SELECT item FROM favs ORDER BY ts DESC LIMIT 32 OFFSET ?1").map_err(|e| e.to_string())?;
    let rows = st.query_map([(page.max(1) as i64 - 1) * 32], |r| r.get::<_, String>(0)).map_err(|e| e.to_string())?;
    Ok(rows.filter_map(|r| r.ok()).filter_map(|s| serde_json::from_str::<Value>(&s).ok()).collect())
}

/// Videos der Creator, denen gefolgt wird: von der Creator-Seite, sonst Suche nach dem Namen (nur Treffer dieses Creators).
pub async fn subs_feed(page: u32) -> Result<Vec<Value>, browser::BrowserError> {
    let names: Vec<(String, String)> = {
        let Ok(db) = db() else { return Ok(vec![]) };
        let Ok(c) = db.lock() else { return Ok(vec![]) };
        let Ok(mut st) = c.prepare("SELECT label, path FROM subs ORDER BY ts DESC LIMIT 8") else { return Ok(vec![]) };
        let Ok(rows) = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) else { return Ok(vec![]) };
        rows.filter_map(|r| r.ok()).collect()
    };
    let mut tasks = Vec::new();
    for (n, path) in names {
        tasks.push(tokio::spawn(async move {
            if valid_user_path(&path) {
                return user(&path, page, None).await.map(|(items, _)| items).unwrap_or_default();
            }
            let items = list(page, Some(&n)).await.unwrap_or_default();
            let want = norm(&n);
            items.into_iter().filter(|it| norm(it["uploader"].as_str().unwrap_or("")) == want).collect::<Vec<_>>()
        }));
    }
    let mut lists = Vec::new();
    for t in tasks {
        lists.push(t.await.unwrap_or_default());
    }
    // Abwechselnd mischen, ohne doppelte Videos
    let mut out: Vec<Value> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
    for i in 0..longest {
        for l in &lists {
            if let Some(it) = l.get(i) {
                if seen.insert(it["key"].as_str().unwrap_or("").to_string()) {
                    out.push(it.clone());
                }
            }
        }
    }
    Ok(out)
}

// ---------- Shorts: kurze Videos aus Kategorien und von gefolgten Creatorn ----------

/// Kategorien von PimpBunny (Slug, Name), Stand Dezember 2026.
pub const CATEGORIES: &[(&str, &str)] = &[
    ("4k", "4K"), ("anal", "Anal"), ("asian", "Asian"), ("bbc", "BBC"), ("bdsm", "BDSM"), ("big-boobs", "Big Boobs"),
    ("bizarre-porn", "Bizarre"), ("blowjob", "Blowjob"), ("bunnies", "Bunnies"), ("bwc", "BWC"), ("cosplay", "Cosplay"),
    ("deep-throat", "Deep Throat"), ("double-penetration", "Double Penetration"), ("exclusive", "Exclusive"), ("feet", "Feet"),
    ("fetish", "Fetish"), ("gang-bang", "Gang Bang"), ("latina", "Latina"), ("lesbian", "Lesbian"),
    ("masturbation", "Masturbation"), ("milf", "MILF"), ("outdoor", "Outdoor"), ("pawg", "PAWG"), ("petite", "Petite"),
    ("seduction", "Seduction"), ("sex", "Sex"), ("striptease", "Striptease"), ("teen", "Teen"), ("threesome", "Threesome"),
];

/// Länge „mm:ss“ oder „h:mm:ss“ in Sekunden.
pub fn dur_secs(s: &str) -> Option<u32> {
    let parts: Vec<u32> = s.split_whitespace().next()?.split(':').map(|p| p.parse().ok()).collect::<Option<_>>()?;
    match parts.as_slice() {
        [m, s] => Some(m * 60 + s),
        [h, m, s] => Some(h * 3600 + m * 60 + s),
        _ => None,
    }
}

/// Videos bis `max` Sekunden. PimpBunny filtert grob in Minuten-Stufen (0, 1, 5 …), genau wird hier nachgefiltert.
fn short_only(items: Vec<Value>, max: u32) -> Vec<Value> {
    items
        .into_iter()
        .filter(|it| dur_secs(it["duration"].as_str().unwrap_or("")).is_some_and(|d| d > 0 && d <= max))
        .filter(|it| solo_title(it["title"].as_str().unwrap_or("")))
        .collect()
}

/// Shorts zeigen nur Solo-Videos: Titel mit Sex, Männern oder Penis fliegen raus.
/// Ganze Wörter aus `BLOCK_WORDS`, Wortanfänge aus `BLOCK_PREFIX`.
const BLOCK_WORDS: &[&str] = &[
    "sex", "cock", "cocks", "dick", "dicks", "penis", "bj", "suck", "sucks", "sucking", "sucked", "cum", "cums", "cumming", "cumshot",
    "facial", "anal", "ride", "rides", "riding", "rode", "cowgirl", "doggy", "doggystyle", "missionary", "handjob", "titjob", "boobjob",
    "footjob", "bbc", "bwc", "threesome", "gangbang", "boyfriend", "bf", "husband", "guy", "guys", "man", "men", "couple", "pounded",
    "drilled", "railed", "banged", "bang", "load", "sperm", "jizz", "swallow", "swallows", "creampie", "throat", "deepthroat", "pov",
    "stepdad", "daddy", "neighbor", "plumber", "teacher", "boss", "friend", "roommate", "bull", "cuckold", "hardcore", "rough", "mouth",
];
const BLOCK_PREFIX: &[&str] = &["fuck", "blowjob", "penetrat", "stepbro", "stepson", "creampie", "cumshot", "gangbang", "threesom", "facefuck", "throatfuck"];

fn solo_title(title: &str) -> bool {
    let t = title.to_lowercase();
    !t.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .any(|w| BLOCK_WORDS.contains(&w) || BLOCK_PREFIX.iter().any(|p| w.starts_with(p)))
}

/// Eine Seite einer Kategorie mit Videos bis 1 Minute.
pub async fn category_shorts(slug: &str, page: u32) -> Result<Vec<Value>, browser::BrowserError> {
    if !CATEGORIES.iter().any(|(s, _)| *s == slug) {
        return Ok(vec![]);
    }
    let url = if page <= 1 {
        format!("https://pimpbunny.com/categories/{slug}/?duration=0%3B1")
    } else {
        format!("https://pimpbunny.com/categories/{slug}/{page}/?duration=0%3B1")
    };
    Ok(short_only(fetch(&url).await?.0, 60))
}

/// Eine Seite eines Creators mit Videos bis 3 Minuten.
pub async fn creator_shorts(path: &str, page: u32) -> Result<Vec<Value>, browser::BrowserError> {
    if !valid_user_path(path) {
        return Ok(vec![]);
    }
    let site = path.trim_start_matches("/pb");
    let url = if page <= 1 {
        format!("https://pimpbunny.com{site}/?duration=0%3B5")
    } else {
        format!("https://pimpbunny.com{site}/{page}/?duration=0%3B5")
    };
    Ok(short_only(fetch(&url).await?.0, 180))
}

/// Creator, denen gefolgt wird (Name, Pfad), nur mit bekannter Creator-Seite.
pub fn sub_paths() -> Vec<(String, String)> {
    let Ok(db) = db() else { return vec![] };
    let Ok(c) = db.lock() else { return vec![] };
    let Ok(mut st) = c.prepare("SELECT label, path FROM subs ORDER BY ts DESC") else { return vec![] };
    let Ok(rows) = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) else { return vec![] };
    rows.filter_map(|r| r.ok()).filter(|(_, p)| valid_user_path(p)).collect()
}

/// Kachel merken, damit Folgen/Like die Creator-Angaben auch ohne Listen-Zwischenspeicher finden.
pub fn remember_item(item: &Value) {
    let Some(key) = item["key"].as_str() else { return };
    if let Ok(mut g) = CACHE.lock() {
        let m = g.get_or_insert_with(HashMap::new);
        let e = m.entry("shorts:".into()).or_insert_with(|| (Instant::now(), Vec::new()));
        e.0 = Instant::now();
        e.1.retain(|it| it["key"].as_str() != Some(key));
        e.1.push(item.clone());
        if e.1.len() > 300 {
            e.1.remove(0);
        }
    }
}
