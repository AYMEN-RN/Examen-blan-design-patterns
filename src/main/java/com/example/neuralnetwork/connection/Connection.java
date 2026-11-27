package com.example.neuralnetwork.connection;

import com.example.neuralnetwork.exception.InvalidWeightException;
import com.example.neuralnetwork.neuron.Neuron;

import java.util.Objects;

/**
 * Connexion orientee entre deux neurones.
 *
 * <ul>
 *   <li>{@code source} : neurone amont dont la sortie est transmise ;</li>
 *   <li>{@code destination} : neurone aval qui recoit la valeur ponderee ;</li>
 *   <li>{@code weight} : poids reel <b>compris entre 0 et 1 inclus</b>.</li>
 * </ul>
 *
 * <p>Le poids est valide a la construction et a chaque modification :
 * un poids hors [0, 1] ou non fini leve {@link InvalidWeightException}.
 */
public class Connection {

    /** Poids par defaut applique aux connexions creees automatiquement. */
    public static final double DEFAULT_WEIGHT = 0.5;

    /** Borne basse inclusive du poids. */
    public static final double MIN_WEIGHT = 0.0;

    /** Borne haute inclusive du poids. */
    public static final double MAX_WEIGHT = 1.0;

    private final Neuron source;
    private final Neuron destination;
    private double weight;

    /**
     * @param source      neurone source (amont), non null
     * @param destination neurone destination (aval), non null
     * @param weight      poids initial dans [0, 1]
     */
    public Connection(Neuron source, Neuron destination, double weight) {
        this.source = Objects.requireNonNull(source, "source ne peut pas etre null");
        this.destination = Objects.requireNonNull(destination, "destination ne peut pas etre null");
        validateWeight(weight);
        this.weight = weight;
        source.addOutgoing(this);
        destination.addIncoming(this);
    }

    /** @return neurone source */
    public Neuron source() {
        return source;
    }

    /** @return neurone destination */
    public Neuron destination() {
        return destination;
    }

    /** @return poids courant dans [0, 1] */
    public double weight() {
        return weight;
    }

    /**
     * @param weight nouveau poids dans [0, 1]
     * @throws InvalidWeightException si {@code weight} hors [0, 1] ou non fini
     */
    public void setWeight(double weight) {
        validateWeight(weight);
        this.weight = weight;
    }

    private static void validateWeight(double weight) {
        if (Double.isNaN(weight) || Double.isInfinite(weight)) {
            throw new InvalidWeightException("Poids non fini : " + weight);
        }
        if (weight < MIN_WEIGHT || weight > MAX_WEIGHT) {
            throw new InvalidWeightException(
                    "Poids hors [0,1] : " + weight + " (attendu entre " + MIN_WEIGHT + " et " + MAX_WEIGHT + ")");
        }
    }

    @Override
    public String toString() {
        return "Connection{source=" + source.id()
                + ", destination=" + destination.id()
                + ", weight=" + weight + "}";
    }
}
