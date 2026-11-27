package com.example.neuralnetwork.layer;

import java.util.Optional;

/**
 * Decorateur concret : <b>monitoring</b> de la propagation d'une couche.
 *
 * <p>Enregistre le nombre d'appels a {@link #forward()} et une copie
 * defensive des dernieres sorties observees. La propagation est strictement
 * deleguee : le resultat renvoye est celui de la couche decoree.
 *
 * <p>L'ordre d'empilement est significatif :
 * <ul>
 *   <li>{@code new MonitoringDecorator(new NormalizationDecorator(layer))} :
 *       le monitoring voit les sorties <b>normalisees</b> ;</li>
 *   <li>{@code new NormalizationDecorator(new MonitoringDecorator(layer))} :
 *       le monitoring voit les sorties <b>brutes</b>, puis la normalisation
 *       s'applique a l'exterieur.</li>
 * </ul>
 */
public final class MonitoringDecorator extends LayerDecorator {

    private long forwardCalls;
    private double[] lastOutputs;

    public MonitoringDecorator(Layer delegate) {
        super(delegate);
    }

    @Override
    public double[] forward() {
        forwardCalls++;
        double[] result = delegate().forward();
        lastOutputs = result.clone();
        return result;
    }

    /** @return nombre d'appels a {@link #forward()} depuis la creation ou le dernier {@link #reset()} */
    public long forwardCalls() {
        return forwardCalls;
    }

    /** @return copie des dernieres sorties observees, ou vide si {@code forward()} n'a jamais ete appele */
    public Optional<double[]> lastOutputs() {
        return lastOutputs == null ? Optional.empty() : Optional.of(lastOutputs.clone());
    }

    /** Remet le compteur et les dernieres sorties a zero. */
    public void reset() {
        forwardCalls = 0;
        lastOutputs = null;
    }

    @Override
    public String toString() {
        return "MonitoringDecorator{delegate=" + delegate() + ", forwardCalls=" + forwardCalls + "}";
    }
}
