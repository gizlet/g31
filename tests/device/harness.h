// Runs a list of checks, each in a process of its own, so that a crash or a
// lost device ends only that check.
//
// usage: PROGRAM [-l] [-s] [-k FILE] [NAME-PREFIX...]
//   -l        print the names and run nothing
//   -s        put all buffers and images into one allocation, if the API has them
//   -k FILE   names of checks that are known to fail, one on a line
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

struct entry {
    char name[64];
    void (*run)(int);
    int arg, known;
};
static struct entry entries[6000];
static int count;
static const struct entry *current;

static int failures, skipped, share, split;
static char why[400];

__attribute__((format(printf, 3, 4))) static void add(void (*run)(int), int arg, const char *fmt, ...) {
    va_list a;
    if (count == sizeof entries / sizeof *entries) abort();
    va_start(a, fmt);
    vsnprintf(entries[count].name, sizeof entries->name, fmt, a);
    va_end(a);
    entries[count].run = run;
    entries[count++].arg = arg;
}

__attribute__((format(printf, 1, 2))) static void fail(const char *fmt, ...) {
    va_list a;
    if (failures++) return; // the first one tells most
    va_start(a, fmt);
    vsnprintf(why, sizeof why, fmt, a);
    va_end(a);
}

static uint32_t bits_of(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return bits;
}

enum { PASSED, FAILED, SKIPPED, KNOWN, CRASHED, RESULTS };

// Report the check that this process runs, and end the process.
__attribute__((noreturn)) static void finish(void) {
    int result = failures ? (current->known ? KNOWN : FAILED) : skipped ? SKIPPED : PASSED;
    static const char *const words[] = {"PASS", "FAIL", "SKIP", "KNOWN"};
    printf("%s %s%s%s\n", current->known && !result ? "FIXED" : words[result], current->name, *why ? ": " : "", why);
    fflush(stdout);
    _exit(result);
}

__attribute__((format(printf, 1, 2), noreturn)) static void skip(const char *fmt, ...) {
    va_list a;
    skipped = 1;
    if (!failures) {
        va_start(a, fmt);
        vsnprintf(why, sizeof why, fmt, a);
        va_end(a);
    }
    finish();
}

static void read_known(const char *file) {
    char line[200];
    FILE *f = fopen(file, "r");
    if (!f) {
        perror(file);
        exit(2);
    }
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, " #\n")] = 0;
        for (int i = 0; i < count; i++) entries[i].known |= !strcmp(entries[i].name, line);
    }
    fclose(f);
}

// `start` prepares the driver in the process of a check, `end` looks at it
// after the check.
static int run_checks(int argc, char **argv, void (*start)(void), void (*end)(void)) {
    int list = 0, total[RESULTS] = {0};
    for (int c; (c = getopt(argc, argv, "ls2k:")) != -1;) {
        if (c == 'l') list = 1;
        else if (c == 's') share = 1;
        else if (c == '2') split = 1;
        else if (c == 'k') read_known(optarg);
        else return 2;
    }
    for (int i = 0; i < count; i++) {
        int picked = optind == argc, status;
        for (int j = optind; j < argc; j++) picked |= !strncmp(entries[i].name, argv[j], strlen(argv[j]));
        if (!picked) continue;
        current = &entries[i];
        if (list) {
            puts(current->name);
            continue;
        }
        fflush(stdout);
        pid_t pid = fork();
        if (!pid) {
            alarm(60);
            start();
            current->run(current->arg);
            end();
            finish();
        }
        if (pid < 0 || waitpid(pid, &status, 0) != pid) {
            perror("fork");
            return 2;
        }
        if (WIFSIGNALED(status)) {
            printf("%s %s: signal %d\n", current->known ? "KNOWN" : "CRASH", current->name, WTERMSIG(status));
            total[current->known ? KNOWN : CRASHED]++;
        } else {
            total[WEXITSTATUS(status) < CRASHED ? WEXITSTATUS(status) : FAILED]++;
        }
    }
    if (!list)
        printf("TOTAL %d passed, %d failed, %d skipped, %d crashed, %d known\n", total[PASSED], total[FAILED], total[SKIPPED],
               total[CRASHED], total[KNOWN]);
    return total[FAILED] || total[CRASHED];
}
