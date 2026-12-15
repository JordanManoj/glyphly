# Security policy

## Supported versions

glyphly is in alpha. Security fixes go into the latest release only.

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Use GitHub's private
vulnerability reporting instead: open the repository's **Security** tab and choose
**Report a vulnerability**. You can expect a first answer within 7 days.

Useful details: the glyphly version, a minimal input (image or PDF) that triggers the
problem, and what happens.

## What glyphly treats as untrusted

Every image and PDF it reads. glyphly decodes them and runs its OCR models on the pixels;
it never executes anything inside them. Model files are downloaded once and checked
against fixed SHA-256 fingerprints before use.
