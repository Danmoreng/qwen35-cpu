"""Pinned Qev decision packages shared by the download and publication tools."""
from typing import NamedTuple


SOURCE_REVISION = '6334efd2d556cad22a3040049efb2887a60e7fb2'


class Release(NamedTuple):
    repository: str
    revision: str
    sha256: str


RELEASES = {
    'q4-425': Release(
        'danmoreng/qev-0.8b-H128-Q4-G32-DOT4',
        'fc805be27e1409630b14b233ad7aac1a6dbb213f',
        'e7d61e7b191de6c2afb8663e8a1f8c5f4d52315e9492db7a690708d744f8dc69',
    ),
    'native-q4': Release(
        'danmoreng/qev-0.8b-Native-Q4',
        'f3a33fdd8fd049b24a07d7c17551be9a59c66e07',
        'e2c5ebf64b16ab943af1398e394cc429dd02c91fe3e0e6f1125f94d0230fa75c',
    ),
}


def validate_candidate(repository, provenance):
    if (provenance.get('base_model') != 'labqoat/qev-0.8b'
            or provenance.get('source_revision') != SOURCE_REVISION):
        raise ValueError('Unexpected Qev source')
    if not any(repository.lower() == release.repository.lower()
               and provenance.get('artifact_sha256') == release.sha256
               for release in RELEASES.values()):
        raise ValueError('Unexpected Qev release candidate for the selected repository')
