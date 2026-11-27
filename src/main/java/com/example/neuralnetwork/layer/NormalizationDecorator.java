package com.example.neuralnetwork.layer;

import com.example.neuralnetwork.neuron.Neuron;

import java.util.List;

/**
 * Decorateur concret : <b>normalisation L2</b> des sorties de la couche.
 *
 * <p><b>Regle exacte :</b> pour un vecteur de sortie {@code x = (x1..xn)}
 * produit par la couche decoree, on calcule la norme euclidienne
 * {@code ||x||2 = sqrt(sum(xi^2))} puis :
 * <pre>yi = xi / ||x||2</pre>
 * Le vecteur resultant est de norme 1 (aux erreurs d'arrondi pres), sauf cas
 * limite ci-dessous. Le signe de chaque composante est conserve et la
 * direction du vecteur est inchangee.
 *
 * <p><b>Valeurs limites (documentees) :</b>
 * <ul>
 *   <li>vecteur nul ({@code ||x||2 = 0}) : le vecteur nul est renvoye tel quel
 *       (aucune division par zero, donc aucun {@code NaN}) ;</li>
 *   <li>valeurs negatives : acceptees, elles sont normalisees en conservant
 *       leur signe ;</li>
 *   <li>valeur non finie ({@code NaN} ou infini) dans la sortie decoree :
 *       {@link IllegalStateException} explicite, car une normalisation n'aurait
 *       pas de sens ;</li>
 *   <li>la norme est calculee avec {@link Math#hypot(double, double)}, stable
 *       numeriquement (pas de debordement du a la somme des carres).</li>
 * </ul>
 *
 * <p><b>Propagation :</b> les valeurs normalisees sont <b>reecrites dans les
 * neurones</b> via {@link Neuron#setOutput(double)}. La couche suivante lit
 * donc bien les sorties normalisees (et non les sorties brutes). Si le
 * decorateur entoure la couche d'entree, il normalise les entrees ; s'il
 * entoure la couche de sortie, il normalise la sortie finale du reseau.
 *
 * <p>La normalisation est idempotente : renormaliser un vecteur de norme 1 le
 * laisse inchange (a l'arrondi pres).
 */
public final class NormalizationDecorator extends LayerDecorator {

    public NormalizationDecorator(Layer delegate) {
        super(delegate);
    }

    @Override
    public double[] forward() {
        double[] raw = delegate().forward();

        double norm = 0.0;
        for (double value : raw) {
            if (!Double.isFinite(value)) {
                throw new IllegalStateException(
                        "Normalisation impossible : sortie non finie (" + value
                                + ") dans la couche '" + name() + "'");
            }
            norm = Math.hypot(norm, value);
        }

        if (norm == 0.0) {
            return raw.clone(); // vecteur nul : reste nul, pas de division par zero
        }

        double[] normalized = new double[raw.length];
        List<Neuron> neurons = delegate().neurons();
        for (int i = 0; i < raw.length; i++) {
            normalized[i] = raw[i] / norm;
            neurons.get(i).setOutput(normalized[i]);
        }
        return normalized;
    }
}
