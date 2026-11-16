import unittest
from backend.ahn_mapping import pitch_to_color, volume_to_font_weight

class MappingTests(unittest.TestCase):
    def test_anchors_and_clamping(self):
        for value,color in [(0,"#83BF9A"),(100,"#83BF9A"),(180,"#FFFFFF"),(280,"#D35634"),(400,"#D35634")]:
            self.assertEqual(pitch_to_color(value,100,180,280),color)
    def test_interpolation(self):
        self.assertEqual(pitch_to_color(140,100,180,280),"#C1DFCC")
        self.assertRegex(pitch_to_color(220,100,180,280),r"^#[0-9A-F]{6}$")
    def test_degenerate(self):
        for bounds in [(100,100,100),(100,100,280),(100,280,280)]:
            self.assertRegex(pitch_to_color(90,*bounds),r"^#[0-9A-F]{6}$")
        self.assertEqual(pitch_to_color(100,100,100,100),"#FFFFFF")
        self.assertEqual(pitch_to_color(400,100,280,280),"#FFFFFF")
        self.assertEqual(pitch_to_color(0,100,100,280),"#FFFFFF")
        self.assertEqual(volume_to_font_weight(1,1,1),500)
    def test_volume(self):
        values=[volume_to_font_weight(i/100,0,1) for i in range(-10,111)]
        self.assertEqual(values[0],300)
        self.assertEqual(values[-1],900)
        self.assertEqual(set(values),{300,500,700,900})
        self.assertEqual(values,sorted(values))
    def test_invalid(self):
        with self.assertRaises(ValueError): pitch_to_color(1,3,2,1)
        with self.assertRaises(ValueError): volume_to_font_weight(1,2,0)
        with self.assertRaises(ValueError): pitch_to_color(float("nan"),1,2,3)
