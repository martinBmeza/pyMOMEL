# Dump the inputs the plugin's default Momel pipeline derives from a Sound,
# so that the Python side can be fed exactly the same data.
#
# Mirrors calculate_momel_targets_extracts.praat: same Pitch settings, same
# silence segmentation, same parameter order.
#
#   praat --run dump_context.praat <sound> <outdir> <min_f0> <max_f0> <step> <sil_params>
#
# Writes into <outdir>:
#   f0.txt        one F0 value per frame, 0 for unvoiced (the Matrix cells)
#   segments.txt  one line per interval: <start> <end> <label>
#   info.txt      duration, frame count

form Dump context
	sentence Sound_file
	sentence Output_folder
	natural left_Pitch_range 60
	natural right_Pitch_range 750
	positive pitch_step 0.01
	sentence silence_parameters -25 0.25 0.05
	word silence_label #
	word sound_label sound
endform

min_f0 = left_Pitch_range
max_f0 = right_Pitch_range

mySound = Read from file... 'sound_file$'
duration = Get total duration

myPitch = To Pitch... pitch_step min_f0 max_f0
myMatrix = To Matrix
nColumns = Get number of columns

deleteFile: output_folder$ + "/f0.txt"
for iCol from 1 to nColumns
	select myMatrix
	value = Get value in cell... 1 iCol
	appendFileLine: output_folder$ + "/f0.txt", fixed$(value, 12)
endfor

select mySound
myTextGrid = To TextGrid (silences)... 'min_f0' 'pitch_step' 'silence_parameters$' 'silence_label$' 'sound_label$'
nIntervals = Get number of intervals... 1

deleteFile: output_folder$ + "/segments.txt"
for iInterval from 1 to nIntervals
	select myTextGrid
	start = Get start point... 1 iInterval
	end = Get end point... 1 iInterval
	label$ = Get label of interval... 1 iInterval
	appendFileLine: output_folder$ + "/segments.txt",
	... fixed$(start, 12), " ", fixed$(end, 12), " ", label$
endfor

deleteFile: output_folder$ + "/info.txt"
appendFileLine: output_folder$ + "/info.txt", "duration ", fixed$(duration, 12)
appendFileLine: output_folder$ + "/info.txt", "n_frames ", nColumns
appendFileLine: output_folder$ + "/info.txt", "pitch_step ", fixed$(pitch_step, 6)
appendFileLine: output_folder$ + "/info.txt", "min_f0 ", min_f0
appendFileLine: output_folder$ + "/info.txt", "max_f0 ", max_f0

select mySound
plus myPitch
plus myMatrix
plus myTextGrid
Remove
