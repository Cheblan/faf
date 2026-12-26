package main

import (
	"html"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// Deliberately independent of the SPA. A trial address must never serve profiles,
// API keys, logs, the engine controls or even the token needed to promote it.
func (s *panelServer) confirmation(w http.ResponseWriter, r *http.Request, srv *http.Server) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Frame-Options", "DENY")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'")
	if err := checkRequest(w, r); err != nil {
		writeError(w, err)
		return
	}
	if r.URL.EscapedPath() != "/confirm" {
		http.NotFound(w, r)
		return
	}

	if r.Method == http.MethodPost {
		var body struct {
			Token string `json:"token"`
		}
		if err := readJSON(r, &body); err != nil {
			writeError(w, err)
			return
		}
		if err := s.confirm(srv, body.Token); err != nil {
			writeError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.NotFound(w, r)
		return
	}
	s.a.configMu.Lock()
	var ms int64
	if t := s.trial; t != nil && t.server == srv {
		ms = time.Until(t.deadline).Milliseconds()
	}
	s.a.configMu.Unlock()
	if ms <= 0 {
		http.Error(w, "Test expired", http.StatusGone)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	page := strings.Replace(confirmPage, "__MS__", strconv.FormatInt(ms, 10), 1)
	io.WriteString(w, strings.Replace(page, "__BIND__", html.EscapeString(srv.Addr), 1))
}

const confirmPage = `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confirm Web UI address · faf</title>
<style>
:root{color-scheme:light dark;font:16px/1.5 system-ui,sans-serif;background:light-dark(#fef7ff,#141218);color:light-dark(#1d1b20,#e6e0e9)}
body{margin:0 auto;padding:clamp(16px,10dvh,112px) 20px;max-width:27rem;overflow-wrap:anywhere}
small{font-weight:600;color:light-dark(#6750a4,#d0bcff)}
h1{font-size:1.45rem;line-height:1.3;margin:1.4rem 0 .8rem}
code{display:block;border-radius:12px;padding:16px;background:light-dark(#ece6f0,#2b2930);font-size:.97rem}
p{margin:1.25rem 0}button{font:inherit;font-weight:600;min-height:48px;padding:10px 22px;color:light-dark(#fff,#381e72);background:light-dark(#6750a4,#d0bcff);border:0;border-radius:12px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}button:focus-visible{outline-offset:4px}
</style>
<main>
<small>faf · Web UI network</small>
<h1>Keep this address?</h1>
<code id="address"></code>
<p>The panel will listen on <strong>__BIND__</strong>. Anyone who can connect can control the engine.</p>
<p>The new connection works. Confirm within <strong id="time"></strong> or faf will keep the previous settings.</p>
<button id="keep" disabled>Keep this address</button>
<p id="result" role="status"></p>
</main>
<script>
const token=location.hash.slice(1);
history.replaceState(null,'','/confirm');
const keep=document.querySelector('#keep'), result=document.querySelector('#result');
document.querySelector('#address').textContent=location.origin;
const deadline=Date.now()+__MS__;
function tick() {
  const seconds=Math.max(0,Math.ceil((deadline-Date.now())/1000));
  document.querySelector('#time').textContent=seconds+' s';
  if (!seconds) {
    clearInterval(timer);
    keep.disabled=true;
    result.textContent='Test expired. Return to your original tab and try again.';
  }
}
const timer=setInterval(tick,250);
keep.disabled=!token;
if (!token) result.textContent='Use the link in Settings to confirm this address.';
tick();
keep.onclick=async()=>{
  keep.disabled=true;
  result.textContent='Saving…';
  try {
    const response=await fetch('/confirm',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token})});
    const data=await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || 'Address could not be saved.');
    clearInterval(timer);
    location.replace('/#settings');
  } catch (error) {
    result.textContent=error.message+' Return to your original tab to check the current address.';
  }
};
</script>
</html>`
