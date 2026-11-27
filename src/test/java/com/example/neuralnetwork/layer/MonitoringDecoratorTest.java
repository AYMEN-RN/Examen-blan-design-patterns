package com.example.neuralnetwork.layer;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link MonitoringDecorator} : comptage des appels a forward, dernieres
 * sorties, remise a zero, ordre d'empilement avec la normalisation.
 */
class MonitoringDecoratorTest {

    private static HiddenLayer hidden(double... biases) {
        HiddenLayer hidden = new HiddenLayer("h", biases.length);
        for (int i = 0; i < biases.length; i++) {
            hidden.neurons().get(i).setBias(biases[i]);
        }
        return hidden;
    }

    @Test
    void startsWithoutObservation() {
        MonitoringDecorator monitor = new MonitoringDecorator(hidden(1.0, 2.0));

        assertEquals(0, monitor.forwardCalls());
        assertTrue(monitor.lastOutputs().isEmpty());
    }

    @Test
    void countsEveryForwardCallAndDelegatesResult() {
        MonitoringDecorator monitor = new MonitoringDecorator(hidden(1.0, 2.0));

        assertArrayEquals(new double[]{1.0, 2.0}, monitor.forward(), 1e-12);
        assertArrayEquals(new double[]{1.0, 2.0}, monitor.forward(), 1e-12);

        assertEquals(2, monitor.forwardCalls());
    }

    @Test
    void recordsLastOutputs() {
        MonitoringDecorator monitor = new MonitoringDecorator(hidden(1.0, 2.0));

        monitor.forward();

        assertArrayEquals(new double[]{1.0, 2.0}, monitor.lastOutputs().orElseThrow(), 1e-12);
    }

    @Test
    void lastOutputsIsADefensiveCopy() {
        MonitoringDecorator monitor = new MonitoringDecorator(hidden(1.0, 2.0));
        monitor.forward();

        double[] copy = monitor.lastOutputs().orElseThrow();
        copy[0] = 99.0;

        assertArrayEquals(new double[]{1.0, 2.0}, monitor.lastOutputs().orElseThrow(), 1e-12);
    }

    @Test
    void resetClearsCountAndLastOutputs() {
        MonitoringDecorator monitor = new MonitoringDecorator(hidden(1.0));
        monitor.forward();

        monitor.reset();

        assertEquals(0, monitor.forwardCalls());
        assertTrue(monitor.lastOutputs().isEmpty());
    }

    @Test
    void insideNormalizationSeesNormalizedOutputs() {
        MonitoringDecorator monitor = new MonitoringDecorator(
                new NormalizationDecorator(hidden(3.0, 4.0)));

        double[] out = monitor.forward();

        assertArrayEquals(new double[]{0.6, 0.8}, out, 1e-12);
        assertArrayEquals(new double[]{0.6, 0.8}, monitor.lastOutputs().orElseThrow(), 1e-12);
    }

    @Test
    void outsideNormalizationSeesRawOutputs() {
        MonitoringDecorator monitor = new MonitoringDecorator(hidden(3.0, 4.0));
        NormalizationDecorator decorator = new NormalizationDecorator(monitor);

        double[] out = decorator.forward();

        assertArrayEquals(new double[]{0.6, 0.8}, out, 1e-12);
        assertArrayEquals(new double[]{3.0, 4.0}, monitor.lastOutputs().orElseThrow(), 1e-12,
                "le monitoring place a l'interieur observe les sorties brutes");
    }

    @Test
    void preservesNeuronsAndMetadata() {
        HiddenLayer hidden = hidden(1.0, 2.0);
        MonitoringDecorator monitor = new MonitoringDecorator(hidden);

        assertEquals("h", monitor.name());
        assertEquals(2, monitor.size());
        assertSame(hidden.neurons().get(0), monitor.neurons().get(0));
        assertSame(hidden.neurons().get(1), monitor.neurons().get(1));
    }
}
