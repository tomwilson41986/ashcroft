"""Builds tests/fixtures/us/FIX_2026-12-05.pdf: a FIXTURE in the layout of an HRN Power Picks track file.

Every horse, score and morning line in it is invented for the parser's tests (us/power_picks_parse.py); none is
data, and 'Fixture Park' is not a track. It holds the cases the review of 4 Dec 2026 asked for: a morning line
printed as "Even", a pick line with no morning line, and a race with a rank missing.

    python tests/fixtures/us/make_power_picks_fixture.py        # needs reportlab (5.0.1 built the file kept here)
"""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

LEFT = ["Race #1", "1:00 ET - FIXTURE Claiming $5,000",
        "# Horse ML Pick Score",
        "1 Fixture Alpha Even 1st 10",
        "2 Fixture Bravo 5/1 2nd 31",
        "3 Fixture Charlie 3rd 40",
        "4 Fixture Delta 8/1 4th 50",
        "Race #3", "2:00 ET - FIXTURE Allowance",
        "# Horse ML Pick Score",
        "1A Fixture India 9/2 1st 12",
        "2 Fixture Juliet 3/1 2nd 20",
        "5 Fixture Kilo 6/1 3rd 33",
        "7 Fixture Lima 10/1 4th 41"]
RIGHT = ["Race #2", "1:30 ET - FIXTURE Maiden",
         "# Horse ML Pick Score",
         "6 Fixture Echo 2/1 1st 11",
         "7 Fixture Foxtrot 7/2 2nd 14",
         "9 Fixture Hotel 12/1 4th 60"]


def build(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    w, h = letter
    c.setFont("Helvetica", 10)
    c.drawString(40, h - 40, "Fixture Park - Saturday, Dec 05, 2026")
    for x, lines in ((40, LEFT), (w / 2 + 20, RIGHT)):
        y = h - 80
        for line in lines:
            c.drawString(x, y, line)
            y -= 16
    c.save()


if __name__ == "__main__":
    build(Path(__file__).with_name("FIX_2026-12-05.pdf"))
