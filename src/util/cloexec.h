// SPDX-License-Identifier: MIT
#ifndef _FLUTTERPI_SRC_UTIL_CLOEXEC_H
#define _FLUTTERPI_SRC_UTIL_CLOEXEC_H

#include <dirent.h>
#include <fcntl.h>
#include <stdlib.h>

/**
 * @brief Marks every open file descriptor of the process (except stdin/out/err) close-on-exec.
 *
 * Some libraries open devices without O_CLOEXEC (e.g. GStreamer's v4l2 elements open the video decoders with O_RDWR
 * only). A child process started meanwhile (the WPE WebKit web and network processes, a helper the app runs) then
 * keeps the device open after we close it. For the Raspberry Pi firmware H.264 decoder that keeps the decoder
 * instance alive: the next decoder never outputs a frame and stopping it hangs the firmware until a reboot.
 */
static inline void fds_set_cloexec(void) {
    DIR *dir = opendir("/proc/self/fd");
    if (dir == NULL) {
        return;
    }

    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        char *end;
        long fd = strtol(entry->d_name, &end, 10);
        if (*end != '\0' || end == entry->d_name || fd <= 2 || fd == dirfd(dir)) {
            continue;
        }

        int flags = fcntl((int) fd, F_GETFD);
        if (flags >= 0 && !(flags & FD_CLOEXEC)) {
            fcntl((int) fd, F_SETFD, flags | FD_CLOEXEC);
        }
    }
    closedir(dir);
}

#endif  // _FLUTTERPI_SRC_UTIL_CLOEXEC_H
