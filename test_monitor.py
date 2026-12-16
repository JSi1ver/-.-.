import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from monitor import Episode, analyze, extract, grayscale
from experiment import DATA, HERE, background

class MonitorTests(unittest.TestCase):
    def test_equal_background(self):
        self.assertEqual(extract(background(),background())[0],"empty")

    def test_uniform_light(self):
        self.assertEqual(extract(background()+35,background())[0],"empty")

    def test_one_event_and_reset(self):
        m=Episode(3)
        seq=["lying"]*5+["unknown"]+["lying"]*3
        self.assertEqual([i+1 for i,s in enumerate(seq) if m.step(s,1)],[3,9])

    def test_bad_limit(self):
        with self.assertRaises(ValueError):
            Episode(0)

    def test_two_objects(self):
        frame=background()
        frame[10:30,10:30]+=80
        frame[10:30,55:75]+=80
        self.assertEqual(extract(frame,background())[0],"unknown")

    def test_border(self):
        frame=background()
        frame[0:20,10:30]+=80
        self.assertEqual(extract(frame,background())[0],"unknown")

    def test_missing_and_atomic_error(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for i in [0,2]:
                Image.open(DATA/"frames"/"000000.png").save(folder/f"{i:06}.png")
            out=folder/"out.csv"
            args=folder,DATA/"background.png",HERE/"model.json",out
            analyze(*args)
            with out.open() as f:
                self.assertEqual(list(csv.DictReader(f))[1]["state"],"unknown")
            prior=out.read_bytes()
            Image.new("L",(15,15)).save(folder/"000002.png")
            with self.assertRaises(ValueError):
                analyze(*args)
            self.assertEqual(out.read_bytes(),prior)

    def test_bad_period(self):
        with self.assertRaises(ValueError):
            analyze(None,None,None,None,float("nan"))

if __name__=="__main__":
    unittest.main()
