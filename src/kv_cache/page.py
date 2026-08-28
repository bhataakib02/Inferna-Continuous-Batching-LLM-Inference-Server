from dataclasses import dataclass


@dataclass
class Page:
    page_id: int
    # physical tensor slice reference, not copied
