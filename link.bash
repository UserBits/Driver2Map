#!/bin/bash

# Source directory: original content to be linked
SOURCE_DIR="/path/to/sd_map_nuscenes_100x200"
# Target directory: where links will be placed
TARGET_DIR="/path/to/driver2map/sdmap"

# Ensure target directory exists
mkdir -p "$TARGET_DIR"

echo "Creating symlinks from $SOURCE_DIR to $TARGET_DIR"

# Iterate over first-level items in source directory
for item in "$SOURCE_DIR"/*; do
    [ ! -e "$item" ] && continue

    basename_item=$(basename "$item")
    target_link="$TARGET_DIR/$basename_item"

    if [ -L "$target_link" ]; then
        unlink "$target_link"
        echo "Removed existing link: $target_link"
    elif [ -e "$target_link" ]; then
        echo "Warning: $target_link exists and is not a symlink, skipping..."
        continue
    fi

    ln -s "$item" "$target_link"
    echo "Created: $target_link -> $item"
done
