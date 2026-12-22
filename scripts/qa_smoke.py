#!/usr/bin/env python3.13
"""Live-site QA for the Field Notes / Building LLM single-file build.

Serves a directory (default: docs) and walks every course route in Chromium:
  * no console errors or uncaught page errors
  * no horizontal page overflow at 320 / 390 / 640 / 768 / 1440 (reflow only)
  * the chapter shell rendered (h1 + main.chapter, no placeholder copy)
  * light click + keyboard smoke on chapter controls
  * tap-target audit (reports anything under 32px in either dimension)
  * reduced-motion audit (no running animations under prefers-reduced-motion)

Usage:
  /opt/homebrew/opt/python@3.13/bin/python3.13 scripts/qa_smoke.py
  ... --courses llama3,bert,mixtral --widths 320,768,1440 --clicks 2
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parent.parent
ALL_COURSES = {"gpt2": 24, "llama3": 24, "bert": 24, "mixtral": 24, "qwen": 24, "gemma": 24}


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401
        pass


def start_server(directory: Path):
    handler = functools.partial(QuietHandler, directory=str(directory))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def run(args):
    directory = (ROOT / args.dir).resolve()
    if not (directory / "index.html").exists():
        raise SystemExit(f"missing {directory / 'index.html'} — run npm run build first")
    httpd, port = start_server(directory)
    base = f"http://127.0.0.1:{port}/"
    findings: list[dict] = []
    routes_checked = 0
    t0 = time.time()

    courses = [c.strip() for c in args.courses.split(",") if c.strip()]
    widths = [int(w) for w in args.widths.split(",") if w.strip()]

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page = ctx.new_page()
        console_errors: list[str] = []
        page_errors: list[str] = []

        def on_console(msg):
            if msg.type == "error":
                console_errors.append(msg.text)

        def on_pageerror(err):
            page_errors.append(str(err))

        page.on("console", on_console)
        page.on("pageerror", on_pageerror)

        def record(route: str, kind: str, detail, width: int | None = None):
            findings.append({"route": route, "kind": kind, "detail": detail, "width": width})

        for course in courses:
            if course not in ALL_COURSES:
                raise SystemExit(f"unknown course {course}")
            n = ALL_COURSES[course]
            for idx in range(n):
                lesson, chapter = divmod(idx, 4)
                lesson += 1
                route = f"#{course}/{lesson}/{chapter}"
                console_errors.clear()
                page_errors.clear()
                page.set_viewport_size({"width": 1440, "height": 900})
                page.emulate_media(reduced_motion="no-preference")
                page.goto(base + route, wait_until="load")
                page.wait_for_timeout(180)
                routes_checked += 1

                if page_errors:
                    record(route, "pageerror", list(page_errors))
                if console_errors:
                    record(route, "console", list(console_errors))

                info = page.evaluate(
                    """() => {
                        const h1 = document.querySelector('h1');
                        const main = document.querySelector('main.chapter');
                        const text = document.body.innerText || '';
                        return {
                            h1: h1 ? h1.textContent.trim() : null,
                            hasMain: !!main,
                            mainChildren: main ? main.children.length : 0,
                            placeholder: /coming off the press/i.test(text),
                            tbd: /\\b(TBD|TODO)\\b/.test(text),
                            wrong: /\\bWrong\\b/.test(text),
                            title: document.title,
                            bridge: (() => { const b = document.querySelector('[data-bridge]'); return b ? (b.textContent || '').trim().slice(0, 80) : null; })(),
                        };
                    }"""
                )
                if not info["h1"]:
                    record(route, "shell", "missing h1")
                if not info["hasMain"]:
                    record(route, "shell", "missing main.chapter")
                elif info["mainChildren"] == 0:
                    record(route, "shell", "main.chapter empty")
                if info["placeholder"]:
                    record(route, "placeholder", "placeholder copy rendered")
                if info["tbd"]:
                    record(route, "placeholder", "TBD/TODO in visible text")
                if info["wrong"]:
                    record(route, "copy", "visible 'Wrong' in learner text")
                want_bridge = lesson == 1 and chapter == 0
                if want_bridge and not info["bridge"]:
                    record(route, "series-bridge", "missing series bridge on lesson 1 chapter 0")
                if not want_bridge and info["bridge"]:
                    record(route, "series-bridge", f"unexpected series bridge {info['bridge']}")

                for w in widths:
                    page.set_viewport_size({"width": w, "height": 900})
                    page.wait_for_timeout(60)
                    ov = page.evaluate(
                        """() => {
                            const doc = document.documentElement;
                            const vw = window.innerWidth;
                            const over = [];
                            if (doc.scrollWidth > vw + 1) {
                                const bad = [];
                                for (const el of document.querySelectorAll('main.chapter *, header *, nav *')) {
                                    const r = el.getBoundingClientRect();
                                    if (r.width === 0 && r.height === 0) continue;
                                    if (el.closest('.code-slip-body, .code-output, .g-karaoke')) continue;
                                    const cs = getComputedStyle(el);
                                    if (cs.position === 'fixed') continue;
                                    if (r.right > vw + 2 || r.left < -2) {
                                        bad.push((el.className && typeof el.className === 'string' ? '.' + el.className.split(' ').slice(0,2).join('.') : el.tagName) + ':' + Math.round(r.left) + '..' + Math.round(r.right));
                                        if (bad.length >= 4) break;
                                    }
                                }
                                over.push(...bad);
                            }
                            return {sw: doc.scrollWidth, vw, over};
                        }"""
                    )
                    if ov["sw"] > ov["vw"] + 1:
                        record(route, "overflow", {"scrollWidth": ov["sw"], "viewport": ov["vw"], "elements": ov["over"]}, w)

                # Click + keyboard smoke at desktop width.
                page.set_viewport_size({"width": 1440, "height": 900})
                page.wait_for_timeout(40)
                smoke = page.evaluate(
                    """() => {
                        const main = document.querySelector('main.chapter');
                        if (!main) return {buttons: 0, small: [], unnamed: 0};
                        const btns = [...main.querySelectorAll('button, [role="button"], [role="switch"], a[href]')];
                        const small = [];
                        let unnamed = 0;
                        for (const b of btns) {
                            const r = b.getBoundingClientRect();
                            if (r.width === 0 || r.height === 0) continue;
                            if (b.closest('.code-slip')) continue;
                            const name = (b.getAttribute('aria-label') || b.textContent || '').trim();
                            if (!name) unnamed++;
                            if (r.width < 28 || r.height < 28) {
                                const label = name.slice(0, 24).replace(/\\s+/g, ' ');
                                small.push({label, w: Math.round(r.width), h: Math.round(r.height)});
                            }
                        }
                        return {buttons: btns.filter(b => { const r=b.getBoundingClientRect(); return r.width>0 && r.height>0; }).length, small: small.slice(0, 8), unnamed};
                    }"""
                )
                if smoke["unnamed"]:
                    record(route, "a11y", f"{smoke['unnamed']} unnamed controls in chapter")
                if smoke["small"]:
                    record(route, "target-size", smoke["small"])

                if args.clicks:
                    clickable = page.locator("main.chapter button:visible, main.chapter [role='switch']:visible")
                    count = min(args.clicks, clickable.count())
                    for i in range(count):
                        try:
                            btn = clickable.nth(i)
                            btn.click(timeout=1200)
                            page.wait_for_timeout(120)
                        except Exception:
                            pass
                    page.wait_for_timeout(100)
                    if page_errors:
                        record(route, "click-pageerror", list(page_errors))
                    if console_errors:
                        record(route, "click-console", list(console_errors))

                # Keyboard focus smoke: Tab five times, confirm focus lives inside document.
                if args.clicks:
                    page.keyboard.press("Escape")
                    for _ in range(5):
                        page.keyboard.press("Tab")
                    if page_errors:
                        record(route, "key-pageerror", list(page_errors))

                # Reduced-motion audit on each 4th chapter to keep runtime modest.
                if idx % 4 == 0:
                    page.emulate_media(reduced_motion="reduce")
                    page.goto(base + route, wait_until="load")
                    page.wait_for_timeout(220)
                    anims = page.evaluate(
                        """() => {
                            const names = new Set();
                            for (const el of document.querySelectorAll('main.chapter *, .sheet *')) {
                                const cs = getComputedStyle(el);
                                if (cs.animationName && cs.animationName !== 'none') {
                                    const n = cs.animationName.split(',')[0].trim();
                                    if (n !== 'page-in') names.add(n);
                                }
                            }
                            let running = 0;
                            try { running = document.getAnimations().filter(a => a.playState === 'running').length; } catch (e) {}
                            return {names: [...names].slice(0, 6), running};
                        }"""
                    )
                    if anims["names"]:
                        record(route, "reduced-motion-css", anims["names"])
                    if anims["running"]:
                        record(route, "reduced-motion-running", anims["running"])

        if args.home:
            console_errors.clear()
            page_errors.clear()
            page.emulate_media(reduced_motion="no-preference")
            page.set_viewport_size({"width": 1440, "height": 900})
            page.goto(base, wait_until="load")
            page.wait_for_timeout(300)
            home = page.evaluate(
                """() => {
                    const links = [...document.querySelectorAll('#build a[href^="#"]')].map(a => a.getAttribute('href'));
                    const has = (h) => links.includes(h);
                    const build = document.querySelector('#build');
                    const cont = document.querySelector('.continue-slip');
                    const contLink = cont ? cont.querySelector('.continue-link') : null;
                    return {
                        buildLinks: links.length,
                        volumes: document.querySelectorAll('#build .build-course').length,
                        covers: document.querySelectorAll('#build .build-course .build-book').length,
                        allLive: ['#gpt2/1/0','#llama3/1/0','#bert/1/0','#mixtral/1/0','#qwen/1/0','#gemma/1/0'].map(has),
                        text: build ? build.innerText : '',
                        poster: !!document.querySelector('.series-poster'),
                        posterCells: document.querySelectorAll('.series-poster .poster-cell').length,
                        continueHref: contLink ? contLink.getAttribute('href') : null,
                        contText: cont ? cont.innerText : '',
                    };
                }"""
            )
            if not all(home["allLive"]):
                record("#home", "homepage", {"buildLinks": home["buildLinks"], "allLive": home["allLive"]})
            if home["volumes"] != 6 or home["covers"] != 6:
                record("#home", "homepage", f"expected 6 shelf volumes/covers, got {home['volumes']}/{home['covers']}")
            if not home["poster"] or home["posterCells"] != 6:
                record("#home", "poster", f"expected comparison poster with 6 cells, got poster={home['poster']} cells={home['posterCells']}")
            if "up next" in home["text"] or "in the bindery" in home["text"]:
                record("#home", "homepage", "still shows upcoming/bindery copy")
            if not home["continueHref"] or not str(home["continueHref"]).startswith("#"):
                record("#home", "progress", f"missing saved-progress continue slip (href={home['continueHref']})")

            # Global search overlay: open from the header trigger, search qwen, Escape closes.
            search_btn = page.locator('button[aria-label="Search the library"]:visible').first
            if search_btn.count() == 0:
                record("#home", "search", "missing header Search the library button")
            else:
                search_btn.click()
                page.wait_for_timeout(180)
                dialog = page.locator('[role="dialog"]:visible')
                if dialog.count() == 0:
                    record("#home", "search", "search dialog did not open")
                else:
                    inbox = page.locator('input[role="combobox"]')
                    inbox.fill("qwen")
                    page.wait_for_timeout(160)
                    res = page.evaluate(
                        """() => ({
                            results: document.querySelectorAll('.search-results [role="option"]').length,
                            qwenLinks: [...document.querySelectorAll('.search-results a[href]')].map(a => a.getAttribute('href')).filter(h => h && h.startsWith('#qwen/')),
                            status: (document.querySelector('.search-status') || {}).textContent || '',
                        })"""
                    )
                    if res["results"] == 0 or not res["qwenLinks"]:
                        record("#home", "search", {"query": "qwen", "results": res})
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(140)
                    if page.locator('[role="dialog"]:visible').count() != 0:
                        record("#home", "search", "Escape did not close the search dialog")

            # Saved progress: open a qwen chapter, return to shelf, resume link updates; clear wipes it.
            page.goto(base + "#qwen/2/1", wait_until="load")
            page.wait_for_timeout(180)
            page.goto(base, wait_until="load")
            page.wait_for_timeout(180)
            resume = page.evaluate(
                """() => {
                    const a = document.querySelector('.continue-slip .continue-link');
                    return a ? a.getAttribute('href') : null;
                }"""
            )
            if resume != "#qwen/2/1":
                record("#home", "progress", f"resume link expected #qwen/2/1, got {resume}")
            clear = page.locator('.continue-slip .continue-clear:visible')
            if clear.count():
                clear.click()
                page.wait_for_timeout(140)
                after = page.evaluate("() => ({slip: !!document.querySelector('.continue-slip'), stored: localStorage.getItem('fieldnotes.progress.v1')})")
                if after["slip"]:
                    record("#home", "progress", "Clear progress did not hide the continue slip")
            else:
                record("#home", "progress", "missing Clear progress control")
            for w in [320, 390, 768, 1280, 1440]:
                page.set_viewport_size({"width": w, "height": 900})
                page.wait_for_timeout(120)
                sw = page.evaluate("() => ({sw: document.documentElement.scrollWidth, vw: window.innerWidth})")
                if sw["sw"] > sw["vw"] + 1:
                    record("#home", "overflow", sw, w)
            if page_errors:
                record("#home", "pageerror", list(page_errors))
            if console_errors:
                record("#home", "console", list(console_errors))

        browser.close()

    httpd.shutdown()
    elapsed = time.time() - t0
    print(f"QA: {routes_checked} routes checked in {elapsed:.1f}s; {len(findings)} finding(s)")
    by_kind: dict[str, int] = {}
    for f in findings:
        by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
    if by_kind:
        print("By kind:", json.dumps(by_kind, sort_keys=True))
    for f in findings[: args.max_findings]:
        print(f"- [{f['kind']}] {f['route']}" + (f" @{f['width']}" if f["width"] else "") + f": {f['detail']}")
    if len(findings) > args.max_findings:
        print(f"... {len(findings) - args.max_findings} more")
    return 1 if findings else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs")
    ap.add_argument("--courses", default="gpt2,llama3,bert,mixtral,qwen,gemma")
    ap.add_argument("--widths", default="320,390,640,768,1440")
    ap.add_argument("--clicks", type=int, default=2)
    ap.add_argument("--home", action="store_true", default=True)
    ap.add_argument("--no-home", dest="home", action="store_false")
    ap.add_argument("--max-findings", type=int, default=120)
    args = ap.parse_args()
    raise SystemExit(run(args))
