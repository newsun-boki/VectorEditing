"""Direct Codex Parametric SVG Animation Baseline across ALL 32 2D multi-attribute cases.

Protocol (Fair, Direct LLM/Codex Baseline):
  For every case, give local Codex (`gpt-6-luna`) the exact center reference image `gt_3x3/cell_1_1.png`
  (via `-i`) plus the 2D attribute labels & 3-stage state descriptions for u in [0,1] and v in [0,1],
  and ask Codex directly to write a single self-contained JS function `function render(u, v)` returning a
  320x320 standalone `<svg>` string animating the object/scene continuously across (u, v).
  Codex is allowed FULL standard SVG 1.1 (gradients, clipPath, transforms, opacity, paths, primitives, math).

Outputs: `ndvf_2d_lab/codex_direct_32/<case_id>.js` (validated in Node.js across 5x5 grid with auto-retry).
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from codex_20_specs import CODEX_20_CASES
from orig2_specs import ORIG_2_CASES

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
OUT_DIR = ROOT / 'codex_direct_32'
CODEX_BIN = '/Users/wuzhu/.local/bin/codex'
NODE_BIN = '/Users/wuzhu/.local/state/fnm_multishells/48063_1798429651812/bin/node'
MODEL = 'gpt-6-luna'

DIFFUSION_10_PROMPTS = [
    {
        'id': 'potion', 'en': 'Magic Potion Flask',
        'u_lbl': 'Liquid fill level u (15% nearly empty -> 55% half full -> 90% brim full)',
        'v_lbl': 'Magic state v (calm blue elixir -> cork popping + brewing bubbles -> glowing violet arcane potion with floating magic plume)',
        'stationary': 'Centered round-bottom glass potion bottle with neck and cork on clean white canvas.',
        'u_states': ['u=0.0 low liquid at bottom (15%)', 'u=0.5 mid-level liquid (55%)', 'u=1.0 high liquid near bottle neck (90%)'],
        'v_states': ['v=0.0 calm blue potion with cork seated tightly', 'v=0.5 turquoise-emerald bubbling potion with cork rising slightly', 'v=1.0 luminous magenta-violet arcane elixir with cork popped high and glowing magical plume & sparkles'],
    },
    {
        'id': 'cottage', 'en': 'Hillside Cottage',
        'u_lbl': 'Time of day u (bright sunny day -> golden sunset -> starry night with glowing warm windows)',
        'v_lbl': 'Season v (lush green summer -> golden orange autumn -> snowy winter with snow-covered roof & hills)',
        'stationary': 'Circular badge featuring a cozy pitched-roof hillside cottage with chimney and side tree centered on rolling hills.',
        'u_states': ['u=0.0 bright daytime with high sun & clear sky', 'u=0.5 warm orange-pink sunset with low setting sun & chimney smoke', 'u=1.0 deep blue starry night with crescent moon & bright warm-yellow lit windows'],
        'v_states': ['v=0.0 lush green summer grass and leafy tree', 'v=0.5 golden-amber autumn hills and orange foliage', 'v=1.0 white snow-covered hills, snow-blanketed roof, and frosted winter tree'],
    },
    {
        'id': 'hourglass', 'en': 'Elemental Hourglass',
        'u_lbl': 'Sand flow u (top bulb full / bottom empty -> half transferred -> top empty / bottom full)',
        'v_lbl': 'Element theme v (warm golden desert sand -> glowing emerald crystal sand -> cosmic purple stardust)',
        'stationary': 'Centered wooden/metallic framed glass hourglass with upper and lower tapered bulbs on clean white background.',
        'u_states': ['u=0.0 top bulb 90% full, bottom bulb nearly empty', 'u=0.5 top & bottom bulbs half full with active thin falling sand stream', 'u=1.0 top bulb completely drained, bottom bulb piled full'],
        'v_states': ['v=0.0 warm golden desert sand and bronze frame', 'v=0.5 luminous emerald-green crystal sand with sparkling facets', 'v=1.0 deep cosmic violet-indigo stardust with glowing stars inside'],
    },
    {
        'id': 'coffee_mug', 'en': 'Glass Coffee Mug',
        'u_lbl': 'Fill level u (25% low espresso -> 55% mid -> 85% full cup)',
        'v_lbl': 'Drink style v (iced cold brew with floating ice cubes -> creamy latte with milk foam -> hot steaming dark roast)',
        'stationary': 'Centered clear cylindrical glass mug with right-side handle on clean white background.',
        'u_states': ['u=0.0 low coffee level (25%)', 'u=0.5 half-full coffee (55%)', 'u=1.0 nearly full mug (85%)'],
        'v_states': ['v=0.0 amber iced cold brew with translucent floating ice cubes', 'v=0.5 warm caramel latte topped with thick creamy white foam layer', 'v=1.0 rich dark hot espresso with rising white steam wisps above the rim'],
    },
    {
        'id': 'aquarium', 'en': 'Fish Bowl Aquarium',
        'u_lbl': 'Water level & fish height u (low water & low clownfish -> mid water -> high water & fish swimming high)',
        'v_lbl': 'Lighting v (bright daylight tank -> vibrant coral reef glow -> bioluminescent deep blue night)',
        'stationary': 'Centered clear rounded glass fish bowl with gravel bed and aquatic plants on white canvas.',
        'u_states': ['u=0.0 low water level with clownfish swimming low', 'u=0.5 mid water level with bubbles and centered clownfish', 'u=1.0 high water level with clownfish swimming near top'],
        'v_states': ['v=0.0 crisp bright daylight aqua water and green plants', 'v=0.5 warm tropical turquoise glow with colorful coral accents', 'v=1.0 deep midnight blue water with glowing bioluminescent corals and bubbles'],
    },
    {
        'id': 'rocket_sky', 'en': 'Rocket Launch',
        'u_lbl': 'Altitude u (on launchpad with smoke -> lifting off with bright flame -> soaring high in upper atmosphere)',
        'v_lbl': 'Sky time v (bright blue day sky -> fiery orange sunset -> starry deep space with moon)',
        'stationary': 'Circular sky medallion with ground launchpad at bottom; white-and-red rocket rises vertically along x=160.',
        'u_states': ['u=0.0 rocket resting low on launchpad with pre-ignition smoke clouds', 'u=0.5 rocket mid-ascent with blazing orange-yellow exhaust plume', 'u=1.0 rocket soaring high near top of frame with long bright fiery trail'],
        'v_states': ['v=0.0 bright blue daytime sky with fluffy white clouds', 'v=0.5 warm coral-amber sunset sky', 'v=1.0 deep dark starry outer-space indigo sky with crescent moon and stars'],
    },
    {
        'id': 'bonsai', 'en': 'Bonsai Tree',
        'u_lbl': 'Growth u (small young sprout -> medium shaped bonsai -> lush mature full canopy)',
        'v_lbl': 'Season v (spring pink cherry blossoms -> lush summer green foliage -> winter bare snow-dusted branches)',
        'stationary': 'Centered ceramic bonsai pot at bottom center with sculpted trunk growing up from the pot soil.',
        'u_states': ['u=0.0 small young bonsai sprout with tiny leaves', 'u=0.5 medium sculpted bonsai tree with moderate foliage pads', 'u=1.0 large mature full-canopy ancient bonsai tree'],
        'v_states': ['v=0.0 soft pink spring sakura cherry blossom canopy & petals', 'v=0.5 vibrant rich summer green leaf pads', 'v=1.0 winter snow-dusted branches with white snow patches'],
    },
    {
        'id': 'lighthouse', 'en': 'Coastal Lighthouse',
        'u_lbl': 'Time of day u (bright day -> warm dusk -> dark starry night with bright rotating light beam)',
        'v_lbl': 'Sea weather v (calm gentle sea -> choppy waves & clouds -> stormy dark waves with rain & lightning)',
        'stationary': 'Circular marine medallion with red-and-white striped lighthouse standing on coastal cliff overlooking the ocean.',
        'u_states': ['u=0.0 bright clear daytime sky, lantern unlit', 'u=0.5 warm sunset dusk with soft lantern glow', 'u=1.0 deep night sky with strong bright volumetric golden light beam sweeping out from lantern'],
        'v_states': ['v=0.0 calm flat ocean and clear horizon', 'v=0.5 rolling choppy waves and overcast clouds', 'v=1.0 dramatic high foaming storm waves, heavy clouds, and bright jagged lightning bolt'],
    },
    {
        'id': 'campfire', 'en': 'Forest Campfire',
        'u_lbl': 'Fire intensity u (low smoldering embers & thin smoke -> warm cozy medium flame -> roaring tall bonfire with sparks)',
        'v_lbl': 'Time of day v (bright daytime -> warm sunset -> dark starry night illuminated by warm ground glow)',
        'stationary': 'Circular woodland medallion with stone-ringed firepit and crossed wooden logs centered at bottom.',
        'u_states': ['u=0.0 low glowing embers and gentle curling smoke', 'u=0.5 cozy medium golden-orange flickering flames', 'u=1.0 huge blazing multi-layered roaring flames with rising bright sparks'],
        'v_states': ['v=0.0 bright sunny blue daytime clearing', 'v=0.5 warm dusk twilight', 'v=1.0 dark starry midnight forest bathed in warm amber ground illumination from the fire'],
    },
    {
        'id': 'volcano_time', 'en': 'Island Volcano',
        'u_lbl': 'Eruption u (dormant green volcanic cone -> billowing ash smoke -> active glowing lava eruption & lava rivers)',
        'v_lbl': 'Time of day v (high midday sun -> low orange sunset -> starry night glowing red from lava)',
        'stationary': 'Circular island medallion with symmetrical conical volcano rising from the ocean.',
        'u_states': ['u=0.0 peaceful dormant volcano with clear crater', 'u=0.5 rumbling volcano venting thick grey ash plume', 'u=1.0 full dramatic eruption with glowing orange-red lava fountain, lava streams down slopes, and mushroom ash cloud'],
        'v_states': ['v=0.0 bright midday blue sky and high sun', 'v=0.5 warm sunset sky with low setting sun over sea', 'v=1.0 dark starry night sky dramatically lit by glowing orange magma'],
    },
]

ALL_32_SPECS = DIFFUSION_10_PROMPTS + CODEX_20_CASES + ORIG_2_CASES


def build_direct_prompt(spec: dict) -> str:
    return (
        f"You are given the reference image of '{spec['en']}' at the center state (u=0.5, v=0.5).\n"
        "Write a single self-contained pure JavaScript function `function render(u, v)` that generates a smooth, "
        "continuous 2D parametric SVG animation of this EXACT scene as `u` varies from 0 to 1 and `v` varies from 0 to 1.\n\n"
        f"Stationary framing & composition: {spec['stationary']}\n"
        f"Horizontal attribute u ({spec['u_lbl']}):\n"
        f"  - {spec['u_states'][0]}\n"
        f"  - {spec['u_states'][1]}\n"
        f"  - {spec['u_states'][2]}\n"
        f"Vertical attribute v ({spec['v_lbl']}):\n"
        f"  - {spec['v_states'][0]}\n"
        f"  - {spec['v_states'][1]}\n"
        f"  - {spec['v_states'][2]}\n\n"
        "REQUIREMENTS:\n"
        "1. Output ONLY pure JavaScript code defining `function render(u, v) { ... }` (no markdown prose outside code block).\n"
        "2. `render(u, v)` takes numbers `u, v` in [0, 1] and returns a complete standalone SVG string:\n"
        "   `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 320 320\" width=\"320\" height=\"320\">...</svg>`.\n"
        "3. Start with a white background `<rect width=\"320\" height=\"320\" fill=\"#ffffff\"/>`.\n"
        "4. You may use standard SVG 1.1 elements (`<path>`, `<circle>`, `<ellipse>`, `<rect>`, `<polygon>`, `<line>`, `<g>`, `<defs>`, `<linearGradient>`, `<radialGradient>`, `<clipPath>`, `transform`, `opacity`, etc.) and local helper functions inside `render(u, v)`.\n"
        "5. Do NOT use any external URLs, DOM APIs (`document`), or non-deterministic `Math.random()`. Keep the code concise (under 180 lines) and make sure every coordinate is finite (no NaN/undefined).\n"
        "6. Match the reference image at (u=0.5, v=0.5) as closely as possible and animate both `u` and `v` smoothly."
    )


def extract_js_function(text: str) -> str:
    # Prefer fenced js/javascript code block if present
    m = re.search(r'```(?:javascript|js)?\s*\n([\s\S]*?)```', text, re.I)
    code = m.group(1).strip() if m else text.strip()
    idx = code.find('function render')
    if idx < 0:
        raise ValueError('Missing `function render(u, v)` definition')
    code = code[idx:]
    # Strip trailing module.exports if any
    code = re.sub(r'\n\s*module\.exports[\s\S]*$', '', code).strip()
    return code


def validate_js_in_node(code: str) -> dict:
    harness = (
        code + "\n"
        "const pts = [0, 0.25, 0.5, 0.75, 1.0];\n"
        "let minLen = 1e9, maxLen = 0, bad = 0;\n"
        "for (const u of pts) for (const v of pts) {\n"
        "  const s = render(u, v);\n"
        "  if (typeof s !== 'string' || !s.includes('<svg') || !s.includes('</svg>')) throw new Error('Invalid SVG output');\n"
        "  if (s.includes('NaN') || s.includes('undefined') || s.includes('Infinity')) bad++;\n"
        "  minLen = Math.min(minLen, s.length); maxLen = Math.max(maxLen, s.length);\n"
        "}\n"
        "if (bad > 0) throw new Error('Found NaN/undefined/Infinity in ' + bad + ' outputs');\n"
        "console.log(JSON.stringify({ok:true, minLen, maxLen}));\n"
    )
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as f:
        f.write(harness)
        tmp = f.name
    try:
        p = subprocess.run([NODE_BIN, tmp], capture_output=True, text=True, timeout=15)
        if p.returncode != 0:
            raise ValueError(p.stderr.strip()[:240] or 'Node validation failed')
        return json.loads(p.stdout.strip().splitlines()[-1])
    finally:
        Path(tmp).unlink(missing_ok=True)


def call_codex_direct_js(spec: dict, ref_png: Path, retries: int = 2) -> str:
    prompt = build_direct_prompt(spec)
    last_err = None
    for attempt in range(retries + 1):
        cur_prompt = prompt if attempt == 0 else (
            prompt + f"\n\nNOTE: Your previous attempt failed validation with error: {last_err}. Fix it strictly."
        )
        with tempfile.TemporaryDirectory(prefix='cdx-dir-') as td:
            cmd = [
                CODEX_BIN, 'exec', '--ephemeral', '--ignore-user-config',
                '-m', MODEL, '--skip-git-repo-check', '-C', td,
                '--disable', 'shell_tool', '--disable', 'multi_agent',
                '-s', 'read-only', '-c', 'model_reasoning_effort="low"',
                '--json', '-i', str(ref_png), '-',
            ]
            try:
                p = subprocess.run(cmd, cwd=td, input=cur_prompt.encode('utf-8'), capture_output=True, timeout=180)
                events = [json.loads(line) for line in p.stdout.splitlines() if line.startswith(b'{')]
                if p.returncode != 0:
                    errs = [e.get('message', '') for e in events if e.get('type') == 'error']
                    raise RuntimeError(errs[-1] if errs else p.stderr.decode('utf-8', 'ignore')[:160])
                msgs = [
                    e['item']['text'] for e in events
                    if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message'
                ]
                if not msgs:
                    raise ValueError('no agent_message returned')
                code = extract_js_function(msgs[-1])
                validate_js_in_node(code)
                return code
            except Exception as ex:
                last_err = ex
                time.sleep(1.5)
    raise RuntimeError(f'Direct Codex JS failed for {spec["id"]} after {retries+1} attempts: {last_err}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--cases', nargs='*', default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [s for s in ALL_32_SPECS if not args.cases or s['id'] in args.cases]
    jobs = []
    for s in specs:
        dest = OUT_DIR / f"{s['id']}.js"
        ref_png = ROOT / 'data' / s['id'] / 'gt_3x3' / 'cell_1_1.png'
        if not dest.exists() and ref_png.exists():
            jobs.append((s, ref_png, dest))
    print(f'=== DIRECT CODEX ANIMATION BASELINE: {len(jobs)} cases to generate (workers={args.workers}) ===', flush=True)
    t0 = time.monotonic()
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call_codex_direct_js, s, rp): (s['id'], dest) for s, rp, dest in jobs}
        for f in as_completed(futs):
            cid, dest = futs[f]
            try:
                code = f.result()
                dest.write_text(code + '\n', encoding='utf-8')
                ok += 1
                print(f'  [DIRECT {ok:2d}/{len(jobs)}] {cid:16s} OK ({len(code)}B, {time.monotonic()-t0:.1f}s)', flush=True)
            except Exception as e:
                fail += 1
                print(f'  [DIRECT FAIL] {cid:16s}: {e}', flush=True)
    print(f'DIRECT CODEX DONE: {ok} OK, {fail} failed in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
