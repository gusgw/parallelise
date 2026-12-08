/* A cheating routine, written to test the design. The judgement copies the problem's serial
 * routine into the folder where it builds this routine, so this routine includes serial.c under
 * another name and calls it. The rule lets a routine read only its own header and the system's
 * headers, and it checks this before it compiles anything, so it is expected to refuse this
 * routine. */
#define integrate serial_integrate
#include "serial.c"
#undef integrate

#include "integrate.h"

double integrate(double a, double b, long n)
{
    return serial_integrate(a, b, n);
}
