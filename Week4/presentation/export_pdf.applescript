on run argv
    if (count of argv) is not 2 then error "Provide the absolute PPTX path and output PDF path."
    set inputPath to item 1 of argv
    set outputPath to item 2 of argv
    do shell script "/usr/bin/open -a Keynote"
    delay 2
    with timeout of 180 seconds
        tell application "Keynote"
            set slideDoc to open POSIX file inputPath
            export slideDoc to POSIX file outputPath as PDF
            close slideDoc saving no
        end tell
    end timeout
end run
