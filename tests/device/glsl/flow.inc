// Ways through nested statements. vkcheck has the same functions as C.

// Returns from inside of two loops.
int found(int a, int b) {
    for (int i = a; i < 40; i += b + 1) {
        for (int j = 0; j < 4; j++) {
            if (i * j == 12) return i + j;
            if (i + j > 36) return 100 + i;
        }
        if (i == 13) break;
    }
    return 7;
}

// Leaves a `switch` from inside of other statements, and goes on with the next section.
int section(int kind, int a) {
    int sum = 0;
    switch (kind) {
    case 0:
        if (a > 40) break;
        sum += 1;
        // falls through
    case 1:
        sum += 10;
        break;
    case 2:
        if (a > 9) {
            if (a < 30) return 50;
            sum += 100;
            break;
        }
        sum += 3;
        break;
    case 3:
        for (int i = 0; i < 5; i++) {
            if (i == a) break;
            sum += 20;
        }
        // falls through
    default:
        sum += 5;
    }
    return sum + 1;
}

// The end of the loop needs a function, and only sometimes.
int rounds(int a, int b) {
    int sum = 0, i = a;
    do {
        i++;
        if (i % 4 == 1) continue;
        switch (i % 8) {
        case 2:
            sum += 3;
            continue;
        case 6:
            if (sum > 20) break;
            sum += 2;
            continue;
        case 7:
            sum += 100;
            break;
        default:
            sum += 1;
        }
        sum += i;
    } while (i < b && found(sum, 1) != 7);
    return sum;
}
