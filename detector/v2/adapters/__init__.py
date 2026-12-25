from detector.v2.adapters.local_engine import LocalCalibratedAdapter
from detector.v2.adapters.hf_text import HFSuperAnnotateAdapter, HFFakespotAdapter
from detector.v2.adapters.sightengine import SightengineImageAdapter, SightengineVideoAdapter
from detector.v2.adapters.hf_media import HFOrganikaSDXLAdapter, HFDeepfakeAudioAdapter

__all__ = [
    "LocalCalibratedAdapter",
    "HFSuperAnnotateAdapter",
    "HFFakespotAdapter",
    "SightengineImageAdapter",
    "SightengineVideoAdapter",
    "HFOrganikaSDXLAdapter",
    "HFDeepfakeAudioAdapter",
]
