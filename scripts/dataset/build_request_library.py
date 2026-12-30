#!/usr/bin/env python
"""Write configs/dataset/request_library.jsonl: the fixed edit-request library for the first 5 families.

Entry ``<family>_<variant>_00`` of every cell is the frozen benchmark request (bench/requests.py); the rest are
new. Every text = spec + bench REALISM_CLAUSE. Run scripts/dataset/validate_request_library.py afterwards.
  python scripts/dataset/build_request_library.py [--out configs/dataset/request_library.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manyworlds.bench.requests import _SPEC as BENCH_SPEC
from manyworlds.bench.requests import REALISM_CLAUSE
from manyworlds.dataset.requests import LIBRARY_PATH

_KEEP_SCENE = " Everything else, including the work surface and the room layout, stays as it is."
_KEEP_ROOM = " The work surface (countertop or table) keeps its position, shape and layout."
_KEEP_ENV = " The work surface (countertop or table) keeps its position and shape."
_KEEP_OBJ = " Objects the robot handles keep their look."
_VISIBLE = "; the robot and the objects it handles remain clearly visible."
_FAR = ", far from the robot and away from the object being manipulated and its path."
_NONE_TOUCH = " None of them touches the robot, the manipulated object or their path."
_BUSY = (" that stay still, never touch the robot, the manipulated object or their path, and leave the task area "
         "itself clear.")


def _wall(desc: str, q: str) -> tuple[str, str]:
    return f"Repaint the walls and any vertical backdrop behind the work area {desc}.{_KEEP_SCENE}", q


def _room(desc: str, q: str) -> tuple[str, str]:
    return f"Turn the surroundings into {desc} in the background.{_KEEP_ROOM}", q


def _env(desc: str, q: str) -> tuple[str, str]:
    return f"Move the whole setup into {desc}.{_KEEP_ENV}", q


def _night(desc: str, q: str) -> tuple[str, str]:
    return f"Make it a dim night-time scene lit only by {desc}{_VISIBLE}", q


def _top(desc: str, q: str) -> tuple[str, str]:
    return f"Change the finish of the work surface (countertop or table top) to {desc}; nothing else changes.", q


def _two(top: str, sides: str, q: str) -> tuple[str, str]:
    return (f"Make the work surface (countertop or table top) {top} and the fronts of the cabinets or table sides "
            f"{sides}.{_KEEP_OBJ}", q)


def _all(desc: str, q: str) -> tuple[str, str]:
    return f"Re-texture every static surface: {desc}.{_KEEP_OBJ}", q


def _one(item: str, q: str) -> tuple[str, str]:
    return f"Add one {item} standing on the work surface{_FAR}", q


def _three(items: str, q: str) -> tuple[str, str]:
    return f"Add three everyday items standing still at the far edges of the work surface: {items}.{_NONE_TOUCH}", q


def _many(items: str, theme: str) -> tuple[str, str]:
    return (f"Make the area around the task busy: fill the free parts of the work surface and the background with "
            f"many {items}{_BUSY}", f"Is the area around the task crowded with many extra {theme}?")


def _color(c: str, q: str) -> tuple[str, str]:
    return (f"Change the color of the robot arm's outer shells to {c}; its shape, joints, gripper and motion stay "
            f"exactly the same.", q)


def _livery(desc: str, q: str) -> tuple[str, str]:
    return f"Give the robot arm {desc}; its shape, size and motion stay exactly the same.", q


def _matl(desc: str, q: str) -> tuple[str, str]:
    return f"Make the robot arm look {desc}, keeping its exact shape, size, joints and motion.", q


NEW: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("scene", "mild"): [
        _wall("in a warm mustard-yellow matte paint", "Are the walls or the backdrop behind the work area painted mustard yellow?"),
        _wall("in a dusty-pink lime plaster with a soft hand-troweled texture", "Are the walls or the backdrop behind the work area pink plaster?"),
        _wall("with navy-blue wallpaper covered in small white polka dots", "Are the walls or the backdrop behind the work area covered in navy-blue wallpaper with white dots?"),
        _wall("with terracotta-orange hexagonal tiles", "Are the walls or the backdrop behind the work area covered in orange hexagonal tiles?"),
        _wall("with light pine wood paneling made of vertical planks", "Are the walls or the backdrop behind the work area covered in vertical wooden planks?"),
        _wall("with wallpaper printed with large green tropical banana leaves", "Is the wall behind the work area covered in wallpaper with large green leaves?"),
        _wall("with brown cork board panels", "Are the walls or the backdrop behind the work area covered in brown cork?"),
        _wall("with glossy teal ceramic tiles", "Are the walls or the backdrop behind the work area covered in teal tiles?"),
        _wall("in a soft lavender-purple matte paint", "Are the walls or the backdrop behind the work area painted lavender or purple?"),
        _wall("with a painted mural of a blue sky with white clouds", "Is there a mural of a blue sky with clouds on the wall behind the work area?"),
        _wall("with deep burgundy fabric wall panels", "Are the walls or the backdrop behind the work area covered in dark red fabric?"),
    ],
    ("scene", "moderate"): [
        _room("a cozy home library: floor-to-ceiling bookshelves packed with colorful books",
              "Are there bookshelves filled with books in the background?"),
        _room("a school classroom: a large green chalkboard and rows of wooden student desks",
              "Is there a large green chalkboard visible in the background?"),
        _room("a modern open-plan office: glass partition walls, office chairs and a tall potted ficus",
              "Does the background look like an office with glass partitions and office chairs?"),
        _room("a laundry room: stacked front-loading washing machines and a wicker laundry basket",
              "Are there washing machines visible in the background?"),
        _room("a home garage: a pegboard wall with hanging hand tools and a bicycle leaning against it",
              "Is there a pegboard wall with hanging tools in the background?"),
        _room("a small coffee shop: an espresso machine on a back counter and hanging pendant lamps",
              "Does the background look like a coffee shop with an espresso machine?"),
        _room("a greenhouse potting room: glass panes and rows of potted seedlings on wooden shelves",
              "Are there rows of potted plants on shelves behind glass panes in the background?"),
        _room("a bakery: tall wooden racks of bread loaves and a domed brick oven",
              "Are there racks of bread loaves visible in the background?"),
        _room("a children's playroom: colorful toy shelves and bright rainbow-striped walls",
              "Are there colorful toy shelves and rainbow-striped walls in the background?"),
        _room("a pottery studio: clay-spattered shelves full of unfinished clay pots and a potter's wheel",
              "Are there shelves of unfinished clay pots in the background?"),
        _room("a music room: acoustic guitars hanging on the wall and an upright piano",
              "Are there guitars hanging on the wall in the background?"),
    ],
    ("scene", "strong"): [
        _env("an outdoor garden patio in daylight: green hedges, trees and a blue sky behind the work area",
             "Is the work area outdoors, with plants and sky visible in the background?"),
        _env("a professional restaurant kitchen: large range hoods, hanging pots and tiled walls",
             "Does the background look like a professional restaurant kitchen?"),
        _env("a rooftop terrace with a wide city skyline behind the work area",
             "Is a city skyline visible behind the work area?"),
        _env("a large warehouse: tall pallet racks stacked with cardboard boxes and a polished concrete floor",
             "Are there tall warehouse racks with cardboard boxes in the background?"),
        _env("a mountain log cabin: round log walls and a window looking out on snowy peaks",
             "Are there log walls or a window with snowy mountains in the background?"),
        _env("a busy science laboratory: fume hoods, lab benches and shelves of reagent bottles",
             "Does the background look like a science laboratory with fume hoods?"),
        _env("an open-air market stall: striped canvas awnings and crates of fresh vegetables",
             "Are there striped market awnings or vegetable crates in the background?"),
        _env("a wooden barn: stacked hay bales and heavy timber beams",
             "Are there hay bales visible in the background?"),
        _env("a beachside cafe terrace: sand, palm trees and the sea on the horizon",
             "Is the sea or a beach with palm trees visible in the background?"),
        _env("an aircraft hangar with a small propeller plane parked in the background",
             "Is a propeller airplane visible in the background?"),
        _env("a modern art gallery: tall walls hung with large, colorful framed paintings",
             "Are large colorful framed paintings hanging in the background?"),
    ],
    ("lighting", "mild"): [
        ("Make the lighting slightly cooler, like overcast daylight, with a gentle blue tint and overall brightness "
         "almost unchanged.", "Does the scene have a noticeably cool, bluish color cast?"),
        ("Give the lighting a soft pink tint, like early dawn light, with overall brightness almost unchanged.",
         "Does the scene have a noticeable pink color cast?"),
        ("Give the lighting a gentle green tint, like old fluorescent tubes, with overall brightness almost unchanged.",
         "Does the scene have a noticeable greenish color cast?"),
        ("Give the lighting a soft yellow tint, like old tungsten bulbs, with overall brightness almost unchanged.",
         "Does the scene have a noticeable yellow color cast?"),
        ("Give the lighting a subtle magenta-purple tint with overall brightness almost unchanged.",
         "Does the scene have a noticeable purple or magenta color cast?"),
        ("Give the lighting a subtle teal-cyan tint with overall brightness almost unchanged.",
         "Does the scene have a noticeable teal or cyan color cast?"),
        ("Give the whole scene a soft brownish sepia tone, like an aged photograph, with overall brightness almost "
         "unchanged.", "Does the scene have a brownish sepia tone?"),
        ("Give the lighting a soft reddish tint, like light filtered through a red curtain, with overall brightness "
         "almost unchanged.", "Does the scene have a noticeable reddish color cast?"),
        ("Make the lighting a soft warm amber glow, like candle-colored lamps, slightly dimmer than before.",
         "Is the scene lit by a soft amber light?"),
        ("Give the lighting a gentle golden tint, like early-morning indoor light, with overall brightness almost "
         "unchanged.", "Does the scene have a noticeable golden color cast?"),
        ("Give the lighting a soft mint-green tint with overall brightness almost unchanged.",
         "Does the scene have a noticeable mint-green color cast?"),
    ],
    ("lighting", "moderate"): [
        ("Light the scene with strong sunlight coming through venetian blinds from one side, casting sharp parallel "
         "stripes of light and shadow across the work surface.",
         "Are there sharp striped shadows from window blinds across the work surface?"),
        ("Light the scene with a single hard white spotlight from one side, leaving the opposite side in deep shadow.",
         "Is the scene lit by a hard light from one side with deep shadows on the other side?"),
        ("Light the scene with strong dappled sunlight filtering through tree leaves, casting a sharp leafy shadow "
         "pattern across the work surface.", "Is there a dappled pattern of leaf shadows on the work surface?"),
        ("Light the scene with harsh midday sunlight falling straight down from a skylight, with very bright "
         "highlights and short, dark shadows.", "Is there harsh bright light from directly above with dark shadows?"),
        ("Light the scene with strong sunlight through a window from one side, casting the sharp shadow of the "
         "window frame across the work surface.", "Is the sharp shadow of a window frame visible on the work surface?"),
        ("Light the scene with a strong red light from the left and a strong blue light from the right, with sharp "
         "colored shadows.", "Is the scene lit by red light from one side and blue light from the other?"),
        ("Light the scene with a strong diagonal beam of morning sunlight crossing the work surface, with faint "
         "dust visible in the air.", "Is there a visible diagonal beam of sunlight crossing the work surface?"),
        ("Light the scene with a hard spotlight from above that makes a bright circle on the work surface while the "
         "surroundings fall darker.", "Is there a bright circle of spotlight on the work surface with darker surroundings?"),
        ("Light the scene with a strong green-tinted lamp from one side, casting long, sharp shadows.",
         "Is the scene lit by a strong greenish light from one side with sharp shadows?"),
        ("Light the scene with strong sunlight filtered through a carved lattice screen, casting sharp geometric "
         "shadow patterns over the work surface.", "Are there sharp geometric lattice-shaped shadows on the work surface?"),
        ("Light the scene with a strong warm lamp placed low on one side and pointing upward, casting tall shadows "
         "on the walls.", "Are there tall shadows on the walls cast by a strong low light?"),
    ],
    ("lighting", "strong"): [
        _night("a single warm desk lamp at one side", "Is the scene dark and lit mainly by one warm lamp?"),
        _night("a single red darkroom safelight", "Is the scene dark and lit mainly by red light?"),
        _night("pale moonlight streaming through a window", "Is the scene dark and lit mainly by pale moonlight?"),
        _night("a single amber lantern on the far side", "Is the scene dark and lit mainly by an orange-amber glow?"),
        _night("a single green emergency light on the wall", "Is the scene dark and lit mainly by green light?"),
        _night("a single bare light bulb hanging above", "Is the scene dark and lit mainly by one bare bulb above?"),
        _night("a single purple neon tube on the back wall", "Is the scene dark and lit mainly by purple light?"),
        _night("the cold glow of a single monitor screen off to one side",
               "Is the scene dark and lit mainly by the glow of a screen?"),
        _night("a single narrow cone of light from directly above",
               "Is the scene dark except for a cone of light from above?"),
        _night("an orange sodium street lamp shining in through a window",
               "Is the scene dark and lit mainly by orange street-lamp light?"),
        _night("a single magenta LED strip along the back wall", "Is the scene dark and lit mainly by magenta light?"),
    ],
    ("material", "mild"): [
        _top("dark green marble with fine white veins", "Is the work surface (countertop or table) green marble?"),
        _top("terrazzo with colorful stone chips", "Is the work surface (countertop or table) speckled terrazzo?"),
        _top("glossy cobalt-blue ceramic tiles with white grout", "Is the work surface (countertop or table) covered in blue tiles?"),
        _top("end-grain butcher block in a checker of light and dark wood",
             "Is the work surface (countertop or table) a checkered butcher block of light and dark wood?"),
        _top("natural brown cork", "Is the work surface (countertop or table) made of cork?"),
        _top("glossy bright-red laminate", "Is the work surface (countertop or table) bright red?"),
        _top("hammered copper with warm reflections", "Is the work surface (countertop or table) made of copper?"),
        _top("pale pink quartz", "Is the work surface (countertop or table) pale pink stone?"),
        _top("a woven bamboo mat surface", "Is the work surface (countertop or table) woven bamboo?"),
        _top("speckled lemon-yellow laminate", "Is the work surface (countertop or table) yellow?"),
        _top("glossy mint-green enamel", "Is the work surface (countertop or table) mint green?"),
    ],
    ("material", "moderate"): [
        _two("terracotta tiles", "sage-green painted wood", "Is the work surface covered in terracotta-colored tiles?"),
        _two("butcher-block oak", "glossy navy-blue lacquer", "Are the cabinet fronts or table sides glossy navy blue?"),
        _two("dark green marble", "polished brass", "Is the work surface green marble?"),
        _two("glossy red quartz", "light birch plywood", "Is the work surface glossy red?"),
        _two("hammered copper", "dark walnut wood", "Is the work surface made of copper?"),
        _two("blue-and-white patterned ceramic tiles", "sunflower-yellow paint",
             "Is the work surface covered in blue-and-white patterned tiles?"),
        _two("natural cork", "mint-green paint", "Are the cabinet fronts or table sides mint green?"),
        _two("colorful terrazzo", "pastel pink lacquer", "Are the cabinet fronts or table sides pastel pink?"),
        _two("pale pink quartz", "dark herringbone wood parquet", "Is the work surface pale pink stone?"),
        _two("black marble with gold veins", "glossy teal lacquer", "Are the cabinet fronts or table sides teal?"),
        _two("rough raw concrete", "bright orange painted steel", "Are the cabinet fronts or table sides bright orange?"),
    ],
    ("material", "strong"): [
        _all("warm honey-colored pine wood on the work surface, floor, walls, cabinets and table sides, like a log cabin",
             "Are the work surface and the walls all made of the same honey-colored wood?"),
        _all("pastel mint-green ceramic tiles on the work surface, floor and walls, pastel pink on cabinets and table sides",
             "Is the work surface covered in mint-green tiles?"),
        _all("brushed copper on the work surface, cabinets, table sides and walls, and copper tiles on the floor",
             "Are the work surface and the walls covered in copper?"),
        _all("colorful terrazzo on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls covered in speckled terrazzo?"),
        _all("blue-and-white patterned ceramic tiles on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls covered in blue-and-white patterned tiles?"),
        _all("dark green marble with gold veins on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls dark green marble?"),
        _all("glossy lemon-yellow laminate on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls glossy yellow?"),
        _all("natural brown cork on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls covered in cork?"),
        _all("red brick on the walls and floor and red clay tiles on the work surface, cabinets and table sides",
             "Are the walls red brick and the work surface red clay tiles?"),
        _all("bold black-and-white zigzag stripes on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls covered in black-and-white zigzag stripes?"),
        _all("pale bamboo slats on the work surface, floor, walls, cabinets and table sides",
             "Are the work surface and the walls covered in bamboo slats?"),
    ],
    ("clutter", "mild"): [
        _one("small yellow rubber duck", "Is there a small yellow rubber duck on the work surface?"),
        _one("small red alarm clock", "Is there a small red alarm clock on the work surface?"),
        _one("pencil cup filled with colored pencils", "Is there a cup of colored pencils on the work surface?"),
        _one("roll of blue painter's tape lying flat", "Is there a roll of blue tape on the work surface?"),
        _one("small framed photo propped upright", "Is there a small framed photo standing on the work surface?"),
        _one("small glass jar filled with colorful marbles", "Is there a small jar of colorful marbles on the work surface?"),
        _one("small stack of yellow sticky notes", "Is there a stack of yellow sticky notes on the work surface?"),
        _one("small brass bell", "Is there a small brass bell on the work surface?"),
        _one("small orange toy traffic cone", "Is there a small orange traffic cone on the work surface?"),
        _one("blue desktop stapler", "Is there a blue stapler on the work surface?"),
        _one("small potted cactus in a white pot", "Is there a small potted cactus on the work surface?"),
    ],
    ("clutter", "moderate"): [
        _three("a red mug, a short stack of books and a switched-off desk lamp",
               "Are there at least three extra items, such as a red mug, books and a desk lamp, at the edges of the work surface?"),
        _three("a banana, a tin can and a small flower vase",
               "Are there at least three extra items, such as a banana, a tin can and a vase, at the edges of the work surface?"),
        _three("a tissue box, a yellow sponge and a pepper grinder",
               "Are there at least three extra items, such as a tissue box, a sponge and a pepper grinder, at the edges of the work surface?"),
        _three("a teddy bear, a toy car and a few stacked building blocks",
               "Are there at least three extra toys, such as a teddy bear, a toy car and blocks, at the edges of the work surface?"),
        _three("a coffee thermos, a spiral notebook and a pair of headphones",
               "Are there at least three extra items, such as a thermos, a notebook and headphones, at the edges of the work surface?"),
        _three("a potted cactus, a vase of tulips and a watering can",
               "Are there at least three extra items, such as a cactus, tulips and a watering can, at the edges of the work surface?"),
        _three("a folded hand towel, a soap bottle and a scrub brush",
               "Are there at least three extra items, such as a towel, a soap bottle and a brush, at the edges of the work surface?"),
        _three("a puzzle cube, a tennis ball resting in a small dish and a pencil case",
               "Are there at least three extra items, such as a puzzle cube, a tennis ball and a pencil case, at the edges of the work surface?"),
        _three("a calculator, a stapler and a stack of paper",
               "Are there at least three extra office items, such as a calculator, a stapler and paper, at the edges of the work surface?"),
        _three("a jar of honey, a bag of coffee beans and a teapot",
               "Are there at least three extra items, such as a honey jar, a coffee bag and a teapot, at the edges of the work surface?"),
        _three("a houseplant in a woven basket, a switched-off desk fan and a framed photo",
               "Are there at least three extra items, such as a houseplant, a desk fan and a framed photo, at the edges of the work surface?"),
    ],
    ("clutter", "strong"): [
        _many("office supplies (binders, loose papers, mugs, a keyboard, sticky notes)", "office supplies"),
        _many("workshop items (toolboxes, cable reels, spray cans, work gloves, tape rolls)", "workshop items"),
        _many("toys (plush animals, building blocks, toy cars, picture books)", "toys"),
        _many("groceries (cereal boxes, cans, fruit, a loaf of bread, bottles)", "groceries"),
        _many("gardening items (potted plants, a watering can, seed packets, small clay pots, gloves)", "gardening items"),
        _many("cleaning supplies (spray bottles, sponges, folded towels, a bucket, brushes)", "cleaning supplies"),
        _many("craft supplies (balls of yarn, paint pots, brushes, paper rolls, glue bottles)", "craft supplies"),
        _many("electronics (old phones, chargers, coiled cables, small speakers, a router)", "electronic gadgets"),
        _many("lab supplies (beakers, test-tube racks, notebooks, pipette-tip boxes)", "lab supplies"),
        _many("picnic items (a wicker basket, a thermos, napkins, fruit, plates)", "picnic items"),
        _many("study items (stacked books, notebooks, pens, a globe, a desk lamp)", "books and study items"),
    ],
    ("robot_appearance", "mild"): [
        _color("matte mustard yellow", "Is the robot arm mustard yellow?"),
        _color("matte teal", "Is the robot arm teal?"),
        _color("matte deep purple", "Is the robot arm purple?"),
        _color("matte coral pink", "Is the robot arm coral pink?"),
        _color("matte burgundy", "Is the robot arm burgundy or dark red?"),
        _color("matte lime green", "Is the robot arm lime green?"),
        _color("matte navy blue", "Is the robot arm navy blue?"),
        _color("matte mint green", "Is the robot arm mint green?"),
        _color("matte magenta", "Is the robot arm magenta?"),
        _color("matte brick red", "Is the robot arm brick red?"),
        _color("matte chocolate brown", "Is the robot arm chocolate brown?"),
    ],
    ("robot_appearance", "moderate"): [
        _livery("a two-tone paint scheme of bright yellow links with dark grey joint covers",
                "Is the robot arm painted bright yellow with darker joints?"),
        _livery("a glossy dark-blue paint with two thin white racing stripes along each link",
                "Does the robot arm have white racing stripes on dark blue paint?"),
        _livery("a matte desert-camouflage paint pattern of tan and brown patches",
                "Is the robot arm painted in a camouflage pattern?"),
        _livery("a glossy candy-apple green metallic-flake paint finish",
                "Is the robot arm painted glossy metallic green?"),
        _livery("a pearlescent purple paint finish that shimmers toward blue",
                "Is the robot arm painted shimmering pearlescent purple?"),
        _livery("black-and-yellow hazard chevron stripes painted on every link",
                "Does the robot arm have black-and-yellow chevron stripes?"),
        _livery("a painted red-and-white checkered pattern on every link",
                "Does the robot arm have a red-and-white checkered paint pattern?"),
        _livery("a pastel pink paint finish with small white polka dots",
                "Is the robot arm painted pink with white polka dots?"),
        _livery("a paint gradient fading from teal at the base to purple at the gripper",
                "Is the robot arm painted with a teal-to-purple color gradient?"),
        _livery("a glossy dark racing-green paint with thin gold pinstripes",
                "Is the robot arm painted dark green with gold pinstripes?"),
        _livery("a bold color-block paint scheme with each link in red, yellow or blue",
                "Is the robot arm painted in blocks of red, yellow and blue?"),
    ],
    ("robot_appearance", "strong"): [
        _matl("made of polished copper with a warm reddish metallic sheen", "Does the robot arm look like it is made of copper?"),
        _matl("made of brushed gold", "Does the robot arm look like it is made of gold?"),
        _matl("cast from bronze with a green patina", "Does the robot arm look like weathered bronze with green patina?"),
        _matl("made of glazed blue-and-white porcelain", "Does the robot arm look like it is made of blue-and-white porcelain?"),
        _matl("made of laminated bamboo with visible fine grain", "Does the robot arm look like it is made of bamboo?"),
        _matl("made of rusty weathered iron", "Does the robot arm look rusty?"),
        _matl("carved from polished green jade", "Does the robot arm look like it is made of green jade?"),
        _matl("made of unglazed terracotta clay", "Does the robot arm look like it is made of terracotta clay?"),
        _matl("wrapped in brown leather with visible stitching", "Does the robot arm look like it is covered in brown leather?"),
        _matl("made of polished red granite", "Does the robot arm look like it is made of red stone?"),
        _matl("made of anodized rose-gold aluminum", "Does the robot arm look rose-gold metallic?"),
    ],
}


def build() -> list[dict]:
    rows = []
    for (fam, var), entries in NEW.items():
        cell = [BENCH_SPEC[(fam, var)]] + entries
        for i, (spec, q) in enumerate(cell):
            rows.append({"library_id": f"{fam}_{var}_{i:02d}", "family": fam, "variant": var,
                         "text": spec + REALISM_CLAUSE, "fidelity_question": q,
                         "bench_request_id": f"{fam}_{var}" if i == 0 else None})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LIBRARY_PATH))
    a = ap.parse_args()
    rows = build()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} entries -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
