// Values that are too many for the registers. vkcheck has the same functions as C.

// Subscripts that only the running shader knows.
int shuffled(int n) {
    int list[180];
    int sum = 0;
    for (int i = 0; i < 180; i++) list[i] = (n >> (i % 7)) * 3 + i;
    for (int i = 0; i < 60; i++) {
        int a = (n + i * 5) % 180, b = (n * 3 + i) % 180, t = list[a];
        list[a] = list[b] + i;
        list[b] = t;
    }
    for (int i = 0; i < 180; i++) sum = (sum * 5 + list[i]) & 65535;
    return sum;
}

// A loop that hands on forty values, and one that never ends, where nobody gets.
int carried(int n) {
    int list[40];
    int sum = 0;
    while (n < 0) {
        sum += 1;
    }
    for (int i = 0; i < 40; i++) list[i] = n * i;
    for (int round = 0; round < n % 9; round++) {
        int first = list[0];
        for (int i = 0; i < 39; i++) list[i] = list[i + 1] + round;
        list[39] = first;
    }
    for (int i = 0; i < 40; i++) sum = (sum * 3 + list[i]) & 65535;
    return sum;
}
