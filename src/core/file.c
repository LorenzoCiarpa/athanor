/* file.c: mmap and pread on POSIX. See file.h. */
#include "core/file.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static ath_status status_from_errno(int e)
{
    switch (e) {
    case ENOENT:
    case ENOTDIR:
        return ATH_ERR_NOT_FOUND;
    case ENOMEM:
        return ATH_ERR_NOMEM;
    case EINVAL:
        return ATH_ERR_INVALID_ARG;
    default:
        return ATH_ERR_IO;
    }
}

ath_status ath_file_open(ath_file *f, const char *path)
{
    f->fd = -1;
    f->size = 0;
    f->data = NULL;

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        ath_log(ATH_LOG_ERROR, "cannot open %s: %s", path, strerror(e));
        return status_from_errno(e);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        ath_log(ATH_LOG_ERROR, "cannot stat %s: %s", path, strerror(e));
        close(fd);
        return status_from_errno(e);
    }
    if (!S_ISREG(st.st_mode)) {
        ath_log(ATH_LOG_ERROR, "%s is not a regular file", path);
        close(fd);
        return ATH_ERR_INVALID_ARG;
    }
    if ((uintmax_t)st.st_size > SIZE_MAX) {
        close(fd);
        return ATH_ERR_RANGE;
    }

    size_t size = (size_t)st.st_size;
    const void *data = NULL;
    if (size > 0) {
        /* MAP_PRIVATE + PROT_READ: the mapping can never write to the file. */
        void *p = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            int e = errno;
            ath_log(ATH_LOG_ERROR, "cannot mmap %s: %s", path, strerror(e));
            close(fd);
            return status_from_errno(e);
        }
        data = p;
    }
    f->fd = fd;
    f->size = size;
    f->data = data;
    return ATH_OK;
}

void ath_file_release(const ath_file *f, const void *p, size_t n)
{
    if (!f || !f->data || !p || !n)
        return;
    const uintptr_t lo = (uintptr_t)f->data, hi = lo + f->size, b = (uintptr_t)p, e = b + n;
    if (b < lo || e > hi || e < b)
        return;
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t b2 = (b + page - 1) / page * page, e2 = e / page * page;
    if (e2 > b2) {
        /* unmapped first: the page cache keeps a page this process maps */
        madvise((void *)b2, e2 - b2, MADV_DONTNEED);
        posix_fadvise(f->fd, (off_t)(b2 - lo), (off_t)(e2 - b2), POSIX_FADV_DONTNEED);
    }
}

void ath_file_prefetch(const ath_file *f, const void *p, size_t n)
{
    if (!f || !f->data || !p || !n)
        return;
    const uintptr_t lo = (uintptr_t)f->data, hi = lo + f->size, b = (uintptr_t)p, e = b + n;
    if (b < lo || e > hi || e < b)
        return;
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t b2 = b / page * page, e2 = (e + page - 1) / page * page;
    madvise((void *)b2, e2 - b2, MADV_WILLNEED);
}

uint64_t ath_file_stamp(const ath_file *f)
{
    struct stat st;
    if (!f || f->fd < 0 || fstat(f->fd, &st) != 0)
        return 0;
    const uint64_t v[] = {(uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_size,
                          (uint64_t)st.st_mtim.tv_sec, (uint64_t)st.st_mtim.tv_nsec};
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++)
        for (int k = 0; k < 8; k++)
            h = (h ^ ((v[i] >> (8 * k)) & 0xff)) * 0x100000001b3ull;
    return h;
}

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22   /* Linux 5.14 */
#endif

void ath_file_populate(const ath_file *f, const void *p, size_t n)
{
    if (!f || !f->data || !p || !n)
        return;
    const uintptr_t lo = (uintptr_t)f->data, hi = lo + f->size, b = (uintptr_t)p, e = b + n;
    if (b < lo || e > hi || e < b)
        return;
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t b2 = b / page * page, e2 = (e + page - 1) / page * page;
    madvise((void *)b2, e2 - b2, MADV_POPULATE_READ);   /* an older kernel refuses it: harmless */
}

ath_status ath_file_pread(const ath_file *f, void *dst, size_t n, uint64_t off)
{
    if (f->fd < 0)
        return ATH_ERR_INVALID_ARG;
    if (off > f->size || n > f->size - off)
        return ATH_ERR_RANGE;
    unsigned char *p = dst;
    while (n > 0) {
        /* Linux transfers at most about 2 GiB per call: loop on short reads. */
        ssize_t r = pread(f->fd, p, n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR)
                continue;
            ath_log(ATH_LOG_ERROR, "pread failed: %s", strerror(errno));
            return ATH_ERR_IO;
        }
        if (r == 0) /* the file shrank after it was opened */
            return ATH_ERR_IO;
        p += r;
        n -= (size_t)r;
        off += (uint64_t)r;
    }
    return ATH_OK;
}

void ath_file_close(ath_file *f)
{
    if (f->data)
        munmap((void *)f->data, f->size);
    if (f->fd >= 0)
        close(f->fd);
    f->fd = -1;
    f->size = 0;
    f->data = NULL;
}

ath_status ath_file_out_open(ath_file_out *o, const char *path)
{
    o->fd = -1;
    o->size = 0;
    int n1 = snprintf(o->path, sizeof o->path, "%s", path);
    int n2 = snprintf(o->tmp, sizeof o->tmp, "%s.%ld.tmp", path, (long)getpid());
    if (n1 < 0 || (size_t)n1 >= sizeof o->path || n2 < 0 || (size_t)n2 >= sizeof o->tmp)
        return ATH_ERR_RANGE;
    o->fd = open(o->tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (o->fd < 0) {
        ath_log(ATH_LOG_ERROR, "cannot create %s: %s", o->tmp, strerror(errno));
        return ATH_ERR_IO;
    }
    return ATH_OK;
}

ath_status ath_file_out_write(ath_file_out *o, const void *p, size_t n)
{
    if (o->fd < 0)
        return ATH_ERR_INVALID_ARG;
    const unsigned char *b = p;
    const uint64_t start = o->size;
    while (n > 0) {
        ssize_t w = write(o->fd, b, n);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            ath_log(ATH_LOG_ERROR, "cannot write %s: %s", o->tmp, strerror(errno));
            return ATH_ERR_IO;
        }
        b += w;
        n -= (size_t)w;
        o->size += (uint64_t)w;
    }
#ifdef SYNC_FILE_RANGE_WRITE
    if (o->size > start)   /* only starts the writes: nothing waits here */
        sync_file_range(o->fd, (off_t)start, (off_t)(o->size - start), SYNC_FILE_RANGE_WRITE);
#else
    (void)start;
#endif
    return ATH_OK;
}

ath_status ath_file_out_commit(ath_file_out *o)
{
    if (o->fd < 0)
        return ATH_ERR_INVALID_ARG;
    if (fdatasync(o->fd) != 0) {
        ath_log(ATH_LOG_ERROR, "cannot write %s: %s", o->tmp, strerror(errno));
        ath_file_out_abort(o);
        return ATH_ERR_IO;
    }
    close(o->fd);
    o->fd = -1;
    if (rename(o->tmp, o->path) != 0) {
        ath_log(ATH_LOG_ERROR, "cannot rename %s to %s: %s", o->tmp, o->path, strerror(errno));
        unlink(o->tmp);
        return ATH_ERR_IO;
    }
    return ATH_OK;
}

void ath_file_out_abort(ath_file_out *o)
{
    if (o->fd < 0)
        return;
    close(o->fd);
    o->fd = -1;
    unlink(o->tmp);
}

bool ath_file_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

ath_status ath_path_join(char *out, size_t cap, const char *dir, const char *name)
{
    size_t dl = strlen(dir);
    const char *sep = (dl > 0 && dir[dl - 1] == '/') ? "" : "/";
    int n = snprintf(out, cap, "%s%s%s", dir, sep, name);
    if (n < 0 || (size_t)n >= cap)
        return ATH_ERR_RANGE;
    return ATH_OK;
}
