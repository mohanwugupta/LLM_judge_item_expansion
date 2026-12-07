"""Presentation-only threshold names; frozen scientific exports stay untouched."""
import re


def display_label(value):
    match=re.fullmatch(r'(?:v4_source_v3_1_|V4 )([ABC])(?:_| )(locked|calibrated)',str(value))
    if not match:return value
    threshold='Original threshold (>0)' if match[2]=='locked' else 'Stricter threshold (>=1)'
    return f'V4 {match[1]} - {threshold}'


def report_text(text):
    for letter in 'ABC':
        for variant in ['locked','calibrated']:
            for identifier in [f'v4_source_v3_1_{letter}_{variant}',f'V4 {letter} {variant}']:
                text=text.replace(identifier,display_label(identifier))
    text=text.replace('Locked >0 and the previously calibrated >=1 threshold',
                      'Original threshold (>0) and stricter threshold (>=1)')
    text=text.replace('locked/calibrated','original threshold (>0)/stricter threshold (>=1)')
    text=text.replace('calibrated-minus-locked','stricter-threshold-minus-original-threshold')
    return text
