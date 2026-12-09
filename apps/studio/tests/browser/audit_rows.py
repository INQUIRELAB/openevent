"""The calm-page audit: every control, readout and action of the classic and basic pages, and every server command,
with where it is on the calm page before and after the redesign, how often it is used, and the click path the page
test follows to reach it on the calm page. The page test (reach_calm.py) reads it.

Tiers on the calm page (after):
  main      visible on the Live screen with no click, or a choice inside a main-surface button's own list (VIEW, NOISE,
            Source); keys count with the button they belong to
  one       one click away: the Details panel (I), the picture-tools menu, the Loop and Speed panels, and the controls
            of the Views, Recordings and Snapshots screens (one rail click)
  hidden    Settings tabs, the three-dot More menu, folded Details cards, Settings > Diagnostics

Path steps (each a real click or key in the browser):
  rail:X        the rail button of screen X          details     open the Details panel if it is closed
  click:CSS     click the first visible match         expand:ID   unfold Details card ID if folded
  text:CSS|T    click the match containing T          tab:T       Settings, then the tab named T
  item:T        click the open menu's item T          key:K       press key K
  hover:CSS     move the pointer over it              snap        take a snapshot first (file mode can)
  sync          await command replies and observed server/UI state
Check: see (CSS that must be visible at the end), text (it must contain), op (a command the last click must send),
live (the function needs the camera: in file mode the control must be reachable and may be disabled), dom (the
readout appears only in a state the test cannot cause, so it must be in the page and reachable when shown).
"""

FREQ_WHY = {
    'user': "user requests: noise cleaning, \"calibrate the current one as noise\", recording, a cleaner page",
    'brief': "default placement in the brief (thin evidence: Studio keeps no command log)",
}


def R(id, area, fn, kind, classic, freq, why, before, after, tier, path, see=None, text=None, op=None, live=False, dom=False, cmd=None, needs=None,
      pre=None, js=None, undo=None, file_js=None):
    return dict(id=id, area=area, fn=fn, kind=kind, classic=classic, freq=freq, why=why, before=before, after=after, tier=tier,
                path=path, see=see, text=text, op=op, live=live, dom=dom, cmd=cmd or op or '', needs=needs, pre=pre, js=js, undo=undo or [],
                file_js=file_js)


def K(id, fn, keys, freq, op=None, pre=None, js=None, undo=None, live=False, needs=None, file_js=None, see=None):
    return R(id, 'Keyboard', fn, 'key', 'Same key', freq, 'brief: keyboard shortcuts keep working', 'Same key', 'Same key', 'main',
             ['rail:live'] + ['key:' + k for k in keys], see=see, op=op, pre=pre, js=js, undo=undo, live=live, needs=needs, file_js=file_js)


ROWS = [
    # ---------- A. top bar ----------
    R('A01', 'Top bar', 'What Studio shows: camera or file, with its state dot', 'readout', 'Top bar, Source', 'often', 'brief: connection state', 'Top bar, Source', 'Top bar, Source', 'main', [], see='#srcBtn #srcDot'),
    R('A02', 'Top bar', 'Open a file or recording from the library', 'control', 'Top bar, Source menu', 'sometimes', 'brief', 'Source menu', 'Source menu', 'main', ['click:#srcBtn'], see='.menu .mi', op=None, cmd='player.open'),
    R('A03', 'Top bar', 'Send a RAW file to Studio (also: drop it on the window)', 'action', 'Top bar, Source menu', 'rarely', 'brief', 'Source menu', 'Source menu', 'main', ['click:#srcBtn'], see='.menu .mi', text='Send a RAW file', cmd='POST /api/v1/imports'),
    R('A04', 'Top bar', 'Event rate (events per second)', 'readout', 'Meters panel, Event rate card (open by default)', 'often', 'brief', 'Top bar, first number', 'Top bar, first number', 'main', [], see='#hnRate', text='events/s'),
    R('A05', 'Top bar', 'Loss line: was anything lost', 'readout', 'Meters panel, Loss ledger chip', 'often', 'brief', 'Top bar, second number', 'Top bar, second number', 'main', [], see='#hnLossT'),
    R('A06', 'Top bar', 'Free disk space', 'readout', 'Meters panel Disk free; status bar', 'often', 'brief', 'Top bar, third number', 'Top bar, third number', 'main', [], see='#hnDisk'),
    R('A07', 'Top bar', 'Connection and camera state chip (offline, no camera, disk full)', 'readout', 'Top bar chip', 'often', 'brief: connection state', 'Top bar chip, when it happens', 'Top bar chip, when it happens', 'main', [], see='#sysChip', dom=True),
    R('A08', 'Top bar', 'Recording time and size chip; motion and export chips', 'readout', 'Top bar chips', 'often', 'brief: Record', 'Top bar chips, while active', 'Top bar chips, while active', 'main', [], see='#recChip', dom=True),
    R('A09', 'Top bar', 'Snapshot (S)', 'action', 'Top bar; basic page Snapshot', 'often', 'brief', 'Top bar', 'Top bar', 'main', ['click:#btnSnap'], see='#btnSnap', op='snapshot'),
    R('A10', 'Top bar', 'Save last N s (the replay buffer as a recording)', 'action', 'Top bar', 'often', 'owner: recording', 'Top bar', 'Top bar', 'main', ['click:#btnSave'], see='#btnSave', op='clip.save_last', live=True),
    R('A11', 'Top bar', 'Record and stop (R)', 'action', 'Top bar', 'often', 'owner: recording', 'Top bar', 'Top bar', 'main', ['click:#btnRec'], see='#btnRec', op='record.start', live=True, undo=['sync', 'click:#btnRec', 'sync']),
    R('A12', 'Top bar', 'Show or hide the Details (meters) panel (I)', 'control', 'Top bar, panel button', 'sometimes', 'brief', 'Top bar, Details', 'Top bar, Details', 'main', [], see='#btnInsp'),
    R('A13', 'Top bar', 'Dark or light theme (T)', 'control', 'Top bar button', 'rarely', 'brief', 'More menu; Settings > Display', 'More menu; Settings > Display', 'hidden', ['click:#btnMore'], see='.menu .mi', text='theme'),
    R('A14', 'Top bar', 'Keyboard shortcuts (?)', 'control', 'Top bar button', 'rarely', 'brief', 'More menu', 'More menu', 'hidden', ['click:#btnMore', 'item:Keyboard shortcuts'], see='.dlg[aria-label="Keyboard shortcuts"]'),
    R('A15', 'Top bar', 'Switch between the calm page and the classic layout', 'control', 'Top bar, New layout link', 'rarely', 'brief', 'More menu (not on a phone: the More button is hidden under 700 px)', 'More menu; Settings > Display > Other pages (also on a phone)', 'hidden', ['tab:Display'], see='#linkClassic'),
    # ---------- B. rail ----------
    R('B01', 'Rail', 'Live screen', 'control', 'Rail', 'often', 'brief', 'Rail', 'Rail', 'main', ['rail:live'], see='#vbar'),
    R('B02', 'Rail', 'All views at once (V)', 'control', 'Rail, Views; view bar More views', 'sometimes', 'brief', 'Rail; VIEW menu', 'Rail; VIEW menu', 'main', ['rail:views'], see='#vwGrid', op=None, cmd='views.subscribe'),
    R('B03', 'Rail', 'Recordings screen, with the count', 'control', 'Rail', 'often', 'brief: the clip list', 'Rail', 'Rail', 'main', ['rail:recordings'], see='#recList'),
    R('B04', 'Rail', 'Snapshots screen, with the count', 'control', 'Rail', 'sometimes', 'brief', 'Rail', 'Rail', 'main', ['rail:snapshots'], see='#snapGal'),
    R('B05', 'Rail', 'Settings', 'control', 'Rail', 'sometimes', 'brief', 'Rail', 'Rail', 'main', ['rail:settings'], see='#spanel .tabs'),
    # ---------- C. view bar ----------
    R('C01', 'View bar', 'Picture style: Polarity, Time surface, Event count, ON only, OFF only (keys 1 to 5)', 'control', 'View bar buttons; basic page buttons', 'often', 'brief: the view', 'VIEW menu', 'VIEW menu', 'main', ['click:#modeBtn', 'item:Event count'], see='#modeBtn', op='render.set', undo=['click:#modeBtn', 'item:Polarity']),
    R('C02', 'View bar', 'More views: Motion, Rhythm, Space-time, Voxel slices', 'control', 'View bar, More views menu', 'sometimes', 'brief: the representation choice', 'VIEW menu', 'VIEW menu', 'main', ['click:#modeBtn', 'item:Rhythm'], see='#modeBtn', op='render.set', undo=['click:#modeBtn', 'item:Polarity']),
    R('C03', 'View bar', 'Picture colours', 'control', 'View bar, colour menu', 'rarely', 'brief', 'VIEW menu; Settings > Display', 'VIEW menu; Settings > Display', 'main', ['click:#modeBtn'], see='.menu .mi', text='Blue and orange'),
    R('C04', 'View bar', 'Noise in the picture: Clean, Max clean, Show everything (N)', 'control', 'View bar Hide specks; Settings > Filters', 'often', 'owner: noise cleaning', 'NOISE menu', 'NOISE menu', 'main', ['click:#noiseBtn', 'text:.npop .nrad|Show everything'], see='.npop', op='noise.set', undo=['text:.npop .nrad|Clean', 'key:Escape']),
    R('C05', 'View bar', 'Camera setup: load, save, revert a set of sensor values', 'control', 'View bar, Preset menu', 'rarely', 'brief: sensor biases are rare; setups are sets of them', 'View bar, SETUP', 'More menu > Camera setups; Settings > Setups', 'hidden', ['click:#btnMore', 'item:Camera setups'], see='#spanel .plist'),
    R('C06', 'View bar', 'Time shown (the picture window; Fade time for Time surface)', 'control', 'View bar slider; basic page Window', 'often', 'brief: the view', 'View bar slider', 'View bar slider', 'main', ['click:#wSl'], see='#wSl input', op='render.set', undo=[]),
    # ---------- D. picture ----------
    R('D01', 'Picture', 'Move and inspect (drag, hover for pixel details)', 'control', 'Left tool strip', 'sometimes', 'brief', 'Picture tools', 'Picture tools', 'main', [], see='#tools .ibtn[data-tool=pan]'),
    R('D02', 'Picture', 'Fit (0), zoom in (+), zoom out (-)', 'control', 'Left tool strip', 'sometimes', 'brief', 'Picture tools', 'Picture tools', 'main', ['click:#tools .ibtn[aria-label^="Zoom in"]'], see='#tools .ibtn[aria-label^="Fit"]'),
    R('D03', 'Picture', 'Use only part of the sensor (draw the window, ROI)', 'control', 'Left tool strip; Settings > Sensor', 'sometimes', 'brief: ROI', 'Picture tools > More', 'Picture tools > More; Settings > Camera', 'one', ['click:#toolMore'], see='.menu .mi', text='Use only part of the sensor'),
    R('D04', 'Picture', 'Draw the motion area', 'control', 'Left tool strip', 'sometimes', 'brief', 'Picture tools > More; Details > Record on motion', 'Picture tools > More; Details > Record on motion', 'one', ['click:#toolMore'], see='.menu .mi', text='Draw the motion area'),
    R('D05', 'Picture', 'Flip left to right (F), flip top to bottom (Shift F), rotate 90 degrees (W)', 'control', 'Left tool strip', 'rarely', 'brief', 'Picture tools > More', 'Picture tools > More', 'one', ['click:#toolMore', 'item:Flip left to right'], see='#paneA', op='render.set', undo=['click:#toolMore', 'item:Flip left to right']),
    R('D06', 'Picture', 'Pixel grid (G)', 'control', 'Left tool strip', 'rarely', 'brief', 'Picture tools > More', 'Picture tools > More', 'one', ['click:#toolMore'], see='.menu .mi', text='Pixel grid'),
    R('D07', 'Picture', 'Pixel details on hover', 'control', 'Left tool strip; Settings > Layout', 'sometimes', 'brief', 'Picture tools > More; Settings > Display', 'Picture tools > More; Settings > Display', 'one', ['click:#toolMore'], see='.menu .mi', text='Pixel details on hover'),
    R('D08', 'Picture', 'Colour key on the picture', 'readout', 'On the picture', 'sometimes', 'brief', 'On the picture', 'On the picture', 'main', [], see='#legendA'),
    R('D09', 'Picture', 'Picture labels: view, zoom, size, replay speed', 'readout', 'On the picture (on by default)', 'rarely', 'calm design: off by default', 'Settings > Display > Picture labels', 'Settings > Display > Picture labels', 'hidden', ['tab:Display'], see='#spanel .tg', text='Picture labels'),
    R('D10', 'Picture', 'File shown shrunk (a large sensor drawn at 320 px)', 'readout', 'Bottom-right notice; basic page source line', 'sometimes', 'notice', 'Bottom-right notice, when shrunk', 'Bottom-right notice, when shrunk', 'main', [], see='#streamNotice', dom=True),
    # ---------- E. Details panel ----------
    R('E01', 'Details', 'Activity: big rate, ON and OFF bars', 'readout', 'Meters panel, Event rate', 'sometimes', 'brief', 'Details > Activity', 'Details > Activity', 'one', ['details'], see='#rateBig'),
    R('E02', 'Details', 'Activity graph and its scale (even, compressed, log)', 'control', 'Meters panel, Lin Sqrt Log', 'rarely', 'brief', 'Details > Activity > Scale', 'Details > Activity > Scale', 'one', ['details', 'click:#scaleBtn'], see='.menu .mi', text='Log'),
    R('E03', 'Details', 'Loss counts: camera to Studio, gaps, recording, picture, rate limit note', 'readout', 'Meters panel, Loss ledger', 'sometimes', 'brief: the loss line', 'Details > Is anything lost? (folded)', 'Details > Is anything lost? (folded)', 'one', ['details', 'expand:cLedger'], see='#lgCap'),
    R('E04', 'Details', 'Show a gap on the timeline', 'action', 'Loss ledger, after a gap', 'rarely', 'brief', 'Details > Is anything lost?, after a gap', 'Details > Is anything lost?, after a gap', 'one', ['details', 'expand:cLedger'], see='#lgGapBtn', dom=True),
    R('E05', 'Details', 'Record on motion: on or off (M)', 'control', 'Meters panel, Motion trigger switch', 'sometimes', 'brief: Pi settings show it off', 'Details > Record on motion', 'Details > Record on motion', 'one', ['details', 'click:#trigToggle'], see='#trigToggle', op='trigger.set', live=True, undo=['sync', 'click:#trigToggle', 'sync']),
    R('E06', 'Details', 'Motion state and the activity gauge', 'readout', 'Meters panel, Motion trigger', 'sometimes', 'brief', 'Details > Record on motion', 'Details > Record on motion', 'one', ['details'], see='#trigState'),
    R('E07', 'Details', 'Motion threshold above normal', 'control', 'Motion trigger, Above bg slider', 'rarely', 'brief: advanced record settings', 'Details > Record on motion (folded options)', 'Details > Record on motion (folded options)', 'hidden', ['details', 'expand:cTrig'], see='#thrSl input'),
    R('E08', 'Details', 'Pause after a motion recording (cooldown)', 'control', 'Motion trigger, Cooldown slider', 'rarely', 'brief: advanced record settings', 'Details > Record on motion (folded options)', 'Details > Record on motion (folded options)', 'hidden', ['details', 'expand:cTrig'], see='#cdSl input'),
    R('E09', 'Details', 'Watch the whole picture or a drawn area', 'control', 'Motion trigger, Area', 'sometimes', 'brief', 'Details > Record on motion (folded options)', 'Details > Record on motion (folded options)', 'hidden', ['details', 'expand:cTrig'], see='#areaSeg'),
    R('E10', 'Details', 'Keep seconds before and after the motion', 'control', 'Motion trigger, Clip steppers', 'rarely', 'brief: advanced record settings', 'Details > Record on motion (folded options)', 'Details > Record on motion (folded options)', 'hidden', ['details', 'expand:cTrig'], see='#preStep'),
    R('E11', 'Details', 'Technical numbers: data rate MB/s, busiest, picture speed (page and server), processor, data chunks, memory, disk, object speed', 'readout', 'Meters panel grid; basic page list', 'rarely', 'brief: raw meters', 'Details > Technical numbers (folded)', 'Details > Technical numbers (folded); Settings > Diagnostics', 'hidden', ['details', 'expand:cTech'], see='#mBw'),
    R('E12', 'Details', 'Studio notifications missed on a slow connection', 'readout', 'Bottom-right notice; basic page', 'rarely', 'notice', 'Bottom-right notice, when it happens', 'Bottom-right notice; Settings > Diagnostics', 'hidden', ['tab:Diagnostics'], see='#diagKv', text='notifications missed'),
    # ---------- F. timeline ----------
    R('F01', 'Timeline', 'Pause or play (Space)', 'control', 'Timeline; basic page Pause', 'often', 'brief: live/pause', 'Timeline', 'Timeline', 'main', ['click:#tPlay'], see='#tPlay', op='pause/play', cmd='player.pause, player.play; at live live.replay', undo=['click:#tPlay']),
    R('F02', 'Timeline', 'Step back or forward one window (arrows; Shift: ten)', 'control', 'Timeline', 'sometimes', 'brief', 'Timeline', 'Timeline', 'main', ['click:#tFwd'], see='#tFwd', op='player.seek', undo=['key:End']),
    R('F03', 'Timeline', 'Back to live (Live button, End, Esc)', 'control', 'Timeline', 'often', 'brief: live/pause', 'Timeline, when not at live', 'Timeline, when not at live', 'main', [], see='#tLive', dom=True, live=True),
    R('F04', 'Timeline', 'Where the picture is: LIVE, REPLAY or FILE tag, the time', 'readout', 'Timeline', 'often', 'brief', 'Timeline', 'Timeline', 'main', [], see='#tcTime'),
    R('F05', 'Timeline', 'Mark a loop start and end, repeat, clear ([ ] L)', 'control', 'Timeline A, B, Loop, Clear', 'sometimes', 'brief', 'Timeline > Loop a section', 'Timeline > Loop a section', 'one', ['click:#tPlay', 'click:#loopBtn', 'click:#tA', 'click:#tFwd', 'click:#loopBtn', 'click:#tB', 'click:#tLoop'], see='#loopPop', op='player.loop', undo=['key:Escape', 'click:#loopBtn', 'click:#tClr', 'key:Escape', 'key:End']),
    R('F06', 'Timeline', 'Playback speed: slider, marks 1/1000 to 100x, real time', 'control', 'Timeline speed slider and marks', 'sometimes', 'brief: playback speed', 'Timeline > Speed', 'Timeline > Speed', 'one', ['click:#speedBtn', 'click:#spTicks button:nth-child(3)'], see='#speedPop', op='player.speed', undo=['key:Escape', 'click:#speedBtn', 'click:#spReal', 'key:Escape', 'key:End']),
    R('F07', 'Timeline', 'Jump to a moment: click or drag on the timeline graph', 'control', 'Timeline graph', 'sometimes', 'brief', 'Timeline graph', 'Timeline graph', 'main', ['click:#tlCanvas'], see='#tlCanvas', op='player.seek', undo=['key:End']),
    R('F08', 'Timeline', 'Timeline graph: activity, replay buffer span, loss and motion marks', 'readout', 'Timeline graph', 'often', 'brief', 'Timeline graph', 'Timeline graph', 'main', [], see='#tlCanvas'),
    # ---------- G. status bar ----------
    R('G01', 'Status bar', 'Sensor size, data format and clock', 'readout', 'Status bar (on by default)', 'rarely', 'calm design: status bar off', 'Settings > Display > Status bar', 'Settings > Display > Status bar', 'hidden', ['tab:Display'], see='#spanel .tg', text='Status bar'),
    R('G02', 'Status bar', 'Replay buffer length and size', 'readout', 'Status bar, Ring', 'rarely', 'brief: ring limits', 'Settings > Recording (holds ...); Save last tooltip; status bar', 'Settings > Recording (holds ...); Save last tooltip; status bar', 'hidden', ['tab:Recording'], see='#ringNow', live=True, needs='camera'),
    R('G03', 'Status bar', 'Wall clock with time zone', 'readout', 'Status bar', 'rarely', 'calm design', 'Settings > Display > Status bar', 'Settings > Display > Status bar', 'hidden', ['tab:Display'], see='#spanel .tg', text='Status bar'),
    # ---------- H. Views screen ----------
    R('H01', 'Views', 'Seven views of the same events; click one to open it large', 'control', 'Views screen', 'sometimes', 'brief', 'Views screen', 'Views screen', 'one', ['rail:views', 'click:#vwGrid [aria-label^="Open Motion"]'], see='#modeBtn', op='render.set', undo=['click:#modeBtn', 'item:Polarity']),
    R('H02', 'Views', 'Per view: fewer or more events, shorter or longer window or depth', 'control', 'Views screen tiles', 'rarely', 'brief', 'Views screen tiles', 'Views screen tiles', 'one', ['rail:views', 'click:#vwGrid [aria-label^="Longer window, Event count"]'], see='#vwGrid', op='views.set', undo=['rail:views', 'click:#vwGrid [aria-label^="Shorter window, Event count"]']),
    R('H03', 'Views', 'Views colours', 'control', 'Views header', 'rarely', 'brief', 'Views header', 'Views header', 'one', ['rail:views', 'click:#vwTheme'], see='.menu .mi'),
    R('H04', 'Views', 'Views drawing rate', 'readout', 'Views header', 'rarely', 'calm design: shown when behind', 'Views header, when behind', 'Views header, when behind', 'one', ['rail:views'], see='#vwFps', dom=True),
    # ---------- I. Recordings ----------
    R('I01', 'Recordings', 'List of recordings and files: name, time, kind, duration, size, activity', 'readout', 'Recordings screen', 'often', 'brief: the clip list', 'Recordings screen', 'Recordings screen', 'main', ['rail:recordings'], see='#recList .clip'),
    R('I02', 'Recordings', 'Disk used and the recordings limit bar', 'readout', 'Recordings header', 'sometimes', 'brief', 'Recordings header', 'Recordings header', 'one', ['rail:recordings'], see='#recStore'),
    R('I03', 'Recordings', 'Replay a recording or file', 'action', 'Recordings row, Replay', 'often', 'brief: the clip list', 'Recordings row', 'Recordings row', 'one', ['rail:recordings', 'rowbtn?:hand_wave2|Replay', 'sync', 'rail:recordings', 'rowbtn:reach_copy|Replay'], see='#rhead', op='player.open'),
    R('I04', 'Recordings', 'Download: lossless archive, metadata JSON, or the RAW file', 'action', 'Recordings row Export menu', 'sometimes', 'brief', 'Recordings row > Export', 'Recordings row > Export', 'one', ['rail:recordings', 'click:#recList .clip .ibtn[aria-label^="Export"]'], see='.menu .mi', cmd='GET /api/v1/clips/{id}/download'),
    R('I05', 'Recordings', 'Check the archive (read it back and compare)', 'action', 'Recordings row Export menu', 'sometimes', 'brief: clip verify', 'Recordings row > Export > Check the archive', 'Recordings row > Export > Check the archive', 'one', ['rail:recordings', 'click:#recList .clip .ibtn[aria-label^="Export"]'], see='.menu', text='Check the archive', live=True, needs='recording', cmd='clip.verify'),
    R('I06', 'Recordings', 'Delete a recording', 'action', 'Recordings row, bin', 'sometimes', 'brief', 'Recordings row, bin', 'Recordings row, bin', 'one', ['rail:recordings'], see='#recList .ibtn[aria-label^="Delete"]', live=True, needs='recording', cmd='DELETE /api/v1/clips/{id}'),
    R('I07', 'Recordings', 'Select two and compare (not real yet: SIM)', 'control', 'Recordings, Compare two', 'rarely', 'brief', 'Recordings header', 'Recordings header', 'one', ['rail:recordings'], see='#btnCmpSel'),
    R('I08', 'Recordings', 'Save last N s from the Recordings screen', 'action', 'Recordings header', 'sometimes', 'owner: recording', 'Recordings header', 'Recordings header', 'one', ['rail:recordings'], see='#btnSaveHere', live=True),
    R('I09', 'Recordings', 'Per recording: events and busiest rate', 'readout', 'Recordings columns', 'rarely', 'calm design: columns hidden', 'Replay header (events); activity line tooltip (busiest)', 'Replay header (events); activity line tooltip (busiest)', 'one', ['rail:recordings', 'rowbtn:reach_copy|Replay'], see='#rMeta', text='events'),
    R('I10', 'Recordings', 'Export as MP4, GIF, PNG sequence (not real yet: SIM)', 'action', 'Export menu', 'rarely', 'brief', 'Export menu', 'Export menu', 'one', ['rail:recordings', 'click:#recList .clip .ibtn[aria-label^="Export"]'], see='.menu .mi', text='SIM'),
    R('I11', 'Recordings', 'Busiest-moment snapshot of a motion recording', 'action', 'Replay header, Peak snapshot', 'rarely', 'brief', 'Replay header, for motion recordings', 'Replay header, for motion recordings', 'one', [], see='#btnPeakSnap', dom=True, live=True),
    # ---------- J. Snapshots ----------
    R('J01', 'Snapshots', 'Snapshot gallery', 'readout', 'Snapshots screen', 'sometimes', 'Pi: 29 snapshots taken so far', 'Snapshots screen', 'Snapshots screen', 'one', ['snap', 'rail:snapshots'], see='#snapGal .snap'),
    R('J02', 'Snapshots', 'Filter: all, manual, motion', 'control', 'Snapshots header', 'rarely', 'brief', 'Snapshots header', 'Snapshots header', 'one', ['rail:snapshots', 'text:#snapFilter button|Manual'], see='#snapFilter'),
    R('J03', 'Snapshots', 'Open a snapshot: PNG, JSON, delete, its recording, next', 'action', 'Snapshot viewer', 'sometimes', 'brief', 'Snapshots > a snapshot', 'Snapshots > a snapshot', 'one', ['snap', 'rail:snapshots', 'click:#snapGal .snap'], see='.dlg.lb', text='Delete', cmd='GET/DELETE /api/v1/snapshots/{id}'),
    R('J04', 'Snapshots', 'Load older snapshots (past 200)', 'action', 'Snapshots, end of the gallery', 'rarely', 'brief', 'Snapshots, when there are more', 'Snapshots, when there are more', 'one', ['rail:snapshots'], see='#snapGal .btn', text='Load older snapshots'),
    # ---------- K. Settings ----------
    R('K01', 'Settings', 'Sensitivity: standard, far away, custom', 'control', 'Settings > Sensor, Bias preset', 'rarely', 'brief: sensor biases', 'Settings > Camera', 'Settings > Camera', 'hidden', ['tab:Camera'], see='#spanel .seg', text='Far away', live=True, cmd='sensor.set'),
    R('K02', 'Settings', 'The six sensor values (biases)', 'control', 'Settings > Sensor', 'rarely', 'brief: sensor biases', 'Settings > Advanced', 'Settings > Advanced', 'hidden', ['tab:Advanced'], see='#spanel input[aria-label="ON contrast"]', live=True, cmd='sensor.set'),
    R('K03', 'Settings', 'Part of the sensor: on, X, Y, width, height, draw, clear (not real yet: SIM)', 'control', 'Settings > Sensor, Region of interest', 'sometimes', 'brief: ROI', 'Settings > Camera; Picture tools > More', 'Settings > Camera; Picture tools > More', 'one', ['tab:Camera'], see='#spanel .tg', text='Use only part of the sensor'),
    R('K04', 'Settings', 'Data rate limit: on and the limit', 'control', 'Settings > Sensor, Event rate control', 'rarely', 'brief', 'Settings > Camera', 'Settings > Camera', 'hidden', ['tab:Camera'], see='#spanel .tg', text="Limit the camera's data rate", live=True, cmd='sensor.set'),
    R('K05', 'Settings', 'Light flicker filter: on, band, duty, start, stop, band-stop', 'control', 'Settings > Sensor, Anti-flicker', 'rarely', 'brief: anti-flicker', 'Settings > Advanced', 'Settings > Advanced', 'hidden', ['tab:Advanced'], see='#spanel input[aria-label="Band, low"]', live=True, cmd='sensor.set'),
    R('K06', 'Settings', 'Sensor noise filter (STC): mode and burst window', 'control', 'Settings > Filters', 'rarely', 'brief: STC', 'Settings > Advanced', 'Settings > Advanced', 'hidden', ['tab:Advanced'], see='#spanel input[aria-label="Burst window"]', live=True, cmd='sensor.set'),
    R('K07', 'Settings', 'Neighbour filter rows (not real yet: SIM; the NOISE menu sets it)', 'control', 'Settings > Filters', 'rarely', 'brief', 'Settings > Advanced', 'Settings > Advanced', 'hidden', ['tab:Advanced'], see='#spanel .tg', text='Keep an event only if neighbours fire too'),
    R('K08', 'Settings', 'Mute stuck pixels at the sensor', 'control', 'Settings > Filters, Mute stuck pixels', 'sometimes', 'brief', 'Settings > Noise', 'NOISE menu; Settings > Noise', 'one', ['click:#noiseBtn'], see='#nzMuteP', live=True, cmd='noise.mute'),
    R('K09', 'Settings', 'Learn noise (with its progress and Cancel)', 'action', 'Settings > Filters, Learn noise', 'often', 'owner: "calibrate the current one as noise"', 'Settings > Noise', 'NOISE menu; Settings > Noise', 'main', ['click:#noiseBtn'], see='#learnBtnP', live=True, cmd='noise.learn'),
    R('K10', 'Settings', 'Undo the last stuck-pixel change (press again to go forward)', 'action', 'Settings > Filters, Undo', 'often', 'brief: Learn noise with Undo', 'Settings > Noise, after a change', 'NOISE menu; Settings > Noise', 'main', ['click:#noiseBtn'], see='#undoBtnP', live=True, cmd='noise.undo'),
    R('K11', 'Settings', 'Forget every stuck pixel', 'action', 'Settings > Filters, Forget', 'sometimes', 'brief', 'Settings > Noise, when pixels are saved', 'NOISE menu; Settings > Noise', 'one', ['click:#noiseBtn'], see='#forgetBtnP', live=True, cmd='noise.forget'),
    R('K12', 'Settings', 'Stuck pixels: how many, and what the sensor holds (the mask view)', 'readout', 'Settings > Filters, Muted pixels; Sensor tab line', 'sometimes', 'brief: the mask view', 'Settings > Noise; NOISE menu only with Show everything', 'NOISE menu; Settings > Noise', 'one', ['click:#noiseBtn'], see='#nzPopLine'),
    R('K13', 'Settings', 'Saved setups: load, save with a name, delete', 'control', 'Settings > Presets', 'rarely', 'brief', 'Settings > Setups; view bar SETUP', 'Settings > Setups; More > Camera setups', 'hidden', ['tab:Setups'], see='#spanel input[aria-label="Setup name"]'),
    R('K14', 'Settings', 'Setup file: show its text, download it', 'action', 'Settings > Presets, Profile file', 'rarely', 'brief', 'Settings > Setups', 'Settings > Setups', 'hidden', ['tab:Setups'], see='#spanel details.disc'),
    R('K15', 'Settings', 'Replay buffer: seconds kept, memory limit', 'control', 'Settings > Capture, Instant replay', 'rarely', 'brief: ring limits', 'Settings > Recording', 'Settings > Recording', 'hidden', ['tab:Recording'], see='#spanel input[aria-label="Keep last"]', cmd='ring.set'),
    R('K16', 'Settings', 'Disk space: recordings limit, keep free (not real yet: SIM)', 'control', 'Settings > Capture, Storage', 'rarely', 'brief: disk limits', 'Settings > Recording', 'Settings > Recording', 'hidden', ['tab:Recording'], see='#spanel input[aria-label="Recordings limit"]'),
    R('K17', 'Settings', 'Motion recordings: before, after, pause between', 'control', 'Settings > Capture, Motion clips', 'rarely', 'brief: advanced record settings', 'Settings > Recording', 'Settings > Recording', 'hidden', ['tab:Recording'], see='#spanel input[aria-label="Before motion"]', cmd='trigger.set'),
    R('K18', 'Settings', 'Object speed: show, known length, draw, clear (not real yet: SIM)', 'control', 'Settings > Capture', 'rarely', 'brief', 'Settings > Recording', 'Settings > Recording', 'hidden', ['tab:Recording'], see='#spanel .tg', text='Show object speed'),
    R('K19', 'Settings', 'Panels: Details, timeline, menu labels, status bar, picture labels, colour key, pixel details', 'control', 'Settings > Layout', 'rarely', 'brief', 'Settings > Display', 'Settings > Display', 'hidden', ['tab:Display'], see='#spanel .tg', text='Menu labels'),
    R('K20', 'Settings', 'Appearance: dark or light, reset the layout', 'control', 'Settings > Layout', 'rarely', 'brief', 'Settings > Display', 'Settings > Display', 'hidden', ['tab:Display'], see='#spanel .btn', text='Reset layout'),
    R('K21', 'Settings', 'Learn the normal motion level again', 'action', 'none (server only)', 'rarely', 'brief: advanced record settings', 'missing', 'Settings > Recording > Motion recordings', 'hidden', ['tab:Recording'], see='#trigRelearn', live=True, cmd='trigger.relearn'),
    R('K22', 'Settings', 'Read the sensor values again from the camera', 'action', 'none (server only)', 'rarely', 'brief: diagnostics', 'missing', 'Settings > Advanced > Sensor values', 'hidden', ['tab:Advanced'], see='#sensRefresh', live=True, cmd='sensor.refresh'),
    R('K23', 'Settings', 'Reset the sensor values to the driver defaults', 'action', 'none (server only)', 'rarely', 'brief: sensor biases', 'missing', 'Settings > Advanced > Sensor values (click twice)', 'hidden', ['tab:Advanced'], see='#sensReset', live=True, cmd='sensor.reset'),
    R('K24', 'Settings', 'Measure the disk write speed', 'action', 'none (server only)', 'rarely', 'brief: diagnostics', 'missing', 'Settings > Diagnostics > Disk', 'hidden', ['tab:Diagnostics', 'click:#diagCal'], see='#diagCal', op='storage.calibrate', undo=['sync']),
    R('K25', 'Settings', 'Raw numbers of the basic view in one list', 'readout', 'Basic page list', 'rarely', 'brief: the API and raw meters', 'spread over Details cards', 'Settings > Diagnostics > Raw numbers', 'hidden', ['tab:Diagnostics'], see='#diagKv', text='Pictures Studio draws'),
    R('K26', 'Settings', 'Addresses for scripts (the HTTP API), the basic view', 'readout', 'none', 'rarely', 'brief: the API', 'missing', 'Settings > Diagnostics > For scripts', 'hidden', ['tab:Diagnostics'], see='#diagApi', text='/api/v1/state'),
    # ---------- M. replay ----------
    R('M01', 'Replay', 'Back to Recordings, closing the player', 'control', 'Replay header', 'often', 'brief: the clip list', 'Replay header', 'Replay header', 'main', ['rail:recordings', 'rowbtn:reach_copy|Replay', 'click:#rBack'], see='#recList', op=None, cmd='player.close'),
    R('M02', 'Replay', 'Recording name, kind, duration, events', 'readout', 'Replay header', 'often', 'brief', 'Replay header', 'Replay header', 'main', ['rail:recordings', 'rowbtn:reach_copy|Replay'], see='#rName', text='reach_copy'),
    R('M03', 'Replay', 'Compare with another recording or live (not real yet: SIM)', 'control', 'Replay header', 'rarely', 'brief', 'Replay header', 'Replay header', 'main', ['rail:recordings', 'rowbtn:reach_copy|Replay'], see='#btnCompare'),
    R('M04', 'Replay', 'Export from the replay header', 'action', 'Replay header', 'sometimes', 'brief', 'Replay header', 'Replay header', 'main', ['rail:recordings', 'rowbtn:reach_copy|Replay', 'click:#btnExport'], see='.menu .mi'),
    # ---------- N. basic page ----------
    R('L01', 'Dialogs', 'Connection lost card with Retry now', 'readout', 'Over the picture, when the connection drops', 'often', 'brief: connection state', 'Over the picture, when it happens', 'Over the picture, when it happens', 'main', [], see='#vcard', dom=True),
    R('L02', 'Dialogs', 'Resize the Details panel and the timeline (drag the edge; double-click resets)', 'control', 'Panel and timeline edges', 'rarely', 'brief', 'Panel and timeline edges', 'Panel and timeline edges', 'one', ['details'], see='#rzI'),
    # ---------- keyboard: every key of the classic page works on the calm page ----------
    K('KB01', 'Picture style 1 to 5', ['3'], 'often', op='render.set', js="S.view.mode === 'count'", undo=['key:1']),
    K('KB02', 'All views and back (V)', ['v'], 'sometimes', js="S.screen === 'views'", undo=['key:v']),
    K('KB03', 'Noise: Clean or Show everything (N)', ['n'], 'often', op='noise.set', undo=['sync', 'key:n', 'sync']),
    K('KB04', 'Snapshot (S)', ['s'], 'often', op='snapshot'),
    K('KB05', 'Record or stop (R)', ['r'], 'often', op='record.start', live=True, undo=['sync', 'key:r', 'sync'], file_js="document.querySelector('#toastSlot').innerText.includes('live camera')"),
    K('KB06', 'Record on motion on or off (M)', ['m'], 'sometimes', op='trigger.set', live=True, undo=['sync', 'key:m', 'sync'], file_js="document.querySelector('#toastSlot').innerText.includes('live camera')"),
    K('KB07', 'Pause or play (Space)', ['Space'], 'often', op='pause/play', undo=['key:Space']),
    K('KB08', 'Step back or forward (arrows, Shift for ten)', ['ArrowRight', 'Shift+ArrowLeft'], 'sometimes', op='player.seek', undo=['key:End']),
    K('KB09', 'Loop start, end, repeat ([ ] L)', ['Space', '[', 'ArrowRight', 'ArrowRight', ']', 'l'], 'sometimes', op='player.loop', undo=['click:#loopBtn', 'click:#tClr', 'key:Escape', 'key:End']),
    K('KB10', 'Back to live (End, Esc)', ['Space', 'End'], 'often', op='live.back', live=True, needs='camera'),
    K('KB11', 'Zoom in, zoom out, fit (+ - 0)', ['+'], 'sometimes', pre='paneA.zoom', js='paneA.zoom > window.__pre', undo=['key:0']),
    K('KB12', 'Flip left to right, top to bottom, rotate (F, Shift F, W)', ['f'], 'rarely', op='render.set', undo=['key:f']),
    K('KB13', 'Pixel grid (G)', ['g'], 'rarely', pre='S.view.grid', js='S.view.grid !== window.__pre', undo=['key:g']),
    K('KB14', 'Details panel (I)', ['i'], 'sometimes', pre='S.layout.insp', js='S.layout.insp !== window.__pre', undo=['key:i']),
    K('KB15', 'Dark or light (T)', ['t'], 'rarely', pre='S.ui', js='S.ui !== window.__pre', undo=['key:t']),
    K('KB16', 'Keyboard shortcuts (?)', ['?'], 'rarely', see='.dlg[aria-label="Keyboard shortcuts"]', undo=['key:Escape']),
    R('N01', 'Basic page', 'Basic view: source line, picture, raw list', 'readout', 'Basic page', 'rarely', 'checks use it', 'missing (no link: only by typing /basic)', 'Settings > Display and Diagnostics link to it', 'hidden', ['tab:Diagnostics'], see='#diagBasic'),
]

# the 35 server commands: the calm control that sends each, and the click that proves it (file mode on a fresh server)
CMDS = [
    ('render.set', 'VIEW menu, keys 1 to 5, Time shown, flips', 'C01', ['click:#modeBtn', 'item:Time surface'], False),
    ('views.set', 'Views screen, a tile\'s fewer or more', 'H02', ['rail:views', 'click:#vwGrid [aria-label^="Shorter window, Event count"]'], False),
    ('views.subscribe', 'Views screen (on entering it)', 'B02', ['rail:views'], False),
    ('live.pause', 'Pause at live (the calm, classic and basic pages: basic sends live.pause; calm and classic send live.replay paused)', 'F01', [], True),
    ('live.play', 'Play a paused replay (basic sends live.play; calm sends player.play or live.replay)', 'F01', [], True),
    ('live.back', 'Live button, End or Esc', 'F03', [], True),
    ('live.replay', 'Pause at live; a speed chosen from live', 'F06', [], True),
    ('player.open', 'Recordings row Replay; Source menu', 'I03', ['rail:recordings', 'rowbtn?:hand_wave2|Replay', 'sync', 'rail:recordings', 'rowbtn:reach_copy|Replay'], False),
    ('player.close', 'Back to Recordings, then Live (live: the page sends live.back, which also closes the player; a file keeps playing in file mode)', 'M01', [], True),
    ('player.play', 'Play (Space) in a replay or file', 'F01', ['click:#tPlay?paused', 'sync', 'click:#tPlay'], False),
    ('player.pause', 'Pause (Space) in a replay or file', 'F01', ['click:#tPlay?ifpaused', 'sync', 'click:#tPlay'], False),
    ('player.seek', 'Timeline graph; step buttons', 'F07', ['click:#tlCanvas'], False),
    ('player.step', 'Step buttons (the page sends player.seek to the stepped time)', 'F02', ['click:#tFwd'], False),
    ('player.speed', 'Speed panel', 'F06', ['click:#speedBtn', 'click:#spTicks button:nth-child(5)'], False),
    ('player.loop', 'Loop a section panel', 'F05', ['click:#loopBtn', 'click:#tA', 'click:#tFwd', 'click:#loopBtn', 'click:#tB', 'click:#tLoop'], False),
    ('record.start', 'Record (R)', 'A11', ['click:#btnRec'], True),
    ('record.stop', 'Record again (R) while recording', 'A11', [], True),
    ('clip.save_last', 'Save last N s', 'A10', ['click:#btnSave'], True),
    ('clip.verify', 'Recordings row Export > Check the archive', 'I05', [], True),
    ('clip.delete', 'Recordings row bin (the page uses DELETE /api/v1/clips/{id})', 'I06', [], True),
    ('trigger.set', 'Details > Record on motion; Settings > Recording (the page sends it with the camera only)', 'E05', [], True),
    ('trigger.relearn', 'Settings > Recording > Learn the normal level again', 'K21', ['tab:Recording', 'click:#trigRelearn'], True),
    ('ring.set', 'Settings > Recording > Replay buffer', 'K15', ['tab:Recording', 'fill:#spanel input[aria-label="Keep last"]|29', 'sync', 'fill:#spanel input[aria-label="Keep last"]|30'], False),
    ('snapshot', 'Snapshot (S)', 'A09', ['click:#btnSnap'], False),
    ('storage.calibrate', 'Settings > Diagnostics > Measure', 'K24', ['tab:Diagnostics', 'click:#diagCal'], False),
    ('sensor.set', 'Settings > Camera and Advanced', 'K02', ['tab:Advanced'], True),
    ('sensor.reset', 'Settings > Advanced > Reset to the driver defaults', 'K23', ['tab:Advanced', 'click:#sensReset', 'click:#sensReset'], True),
    ('sensor.refresh', 'Settings > Advanced > Read again from the camera', 'K22', ['tab:Advanced', 'click:#sensRefresh'], True),
    ('noise.set', 'NOISE menu; N', 'C04', ['click:#noiseBtn', 'text:.npop .nrad|Max clean'], False),
    ('noise.mute', 'NOISE menu Mute switch; Settings > Noise', 'K08', ['click:#noiseBtn', 'click:#nzMuteP'], True),
    ('noise.learn', 'NOISE menu Learn noise; Settings > Noise', 'K09', ['click:#noiseBtn', 'click:#learnBtnP'], True),
    ('noise.cancel', 'Cancel while Learn noise runs (NOISE menu, Settings > Noise)', 'K09', [], True),
    ('noise.undo', 'NOISE menu Undo; Settings > Noise', 'K10', ['click:#noiseBtn', 'click:#undoBtnP'], True),
    ('noise.forget', 'NOISE menu Forget; Settings > Noise', 'K11', ['click:#noiseBtn', 'click:#forgetBtnP'], True),
]
