# Decoding and measurement

Python program (method version 1.1.0) that decodes RGB or grayscale height images and measures the nine parameters.

Files to be placed here: the `app/` folder, `settings_v1.1.json`, self-tests and `CHANGELOG_v1.1.md`.

Fixed settings: channel threshold 25 for all channels; minimum roof height 3 m; minimum 8-connected component 50 pixels; measurement within the case site rectangle; central plaza ratio from manual plaza masks minus plaza–building overlap. Diagnostic outputs include `void_px_frac`, `transition_px_frac`, `outside_site_frac` and `background_failure`.

The Grasshopper decoding definition of the initial submission, which used channel-specific thresholds, is superseded.
