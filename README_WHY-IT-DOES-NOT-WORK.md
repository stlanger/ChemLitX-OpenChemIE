# Why it does not work as intended

The reason is the implementation in:

chemrxnextractor.py: 
- `get_paragraphs_from_pdf(self, pages)`:
    - the function does not return any real text offsets by default
    - the function modifies the text (which would break character counting for the GUI)
    - it is difficult to implement my own offset counting, since the function is not well documented
- replacing this functionality using my other implementation (with spacy) fails, there is no suitable version for openchemie

For now I will revert back to using my own modified chemrxnextractor version in conjuction with openchemie


